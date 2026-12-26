using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Holds the state of one thread block inside a <see cref="ClusterRuntime"/>: its threads, shared memory,
/// block barrier, warp meetings, and sub-group meetings.
/// </summary>
internal sealed class ThreadBlock : IDisposable
{
    // A warp has a thread for every bit of a mask.
    public const int WarpSize = sizeof(uint) * 8;

    private readonly CudaThread[] _threads;
    private readonly List<WarpMeeting>[] _warpMeetings;
    private readonly List<ClusterRuntime.CoalescedMeeting>[] _coalescedMeetings;
    private readonly List<ClusterRuntime.SubGroupMeeting> _subGroupMeetings = [];
    private readonly List<ClusterRuntime.ArrivalWaitMeeting> _blockWaiters = [];
    private readonly uint[] _liveLanes;
    private readonly uint[] _waitingLanes;
    private BlockMeeting? _blockMeeting;
    private int _live;

    public ThreadBlock(
        ClusterRuntime runtime,
        ClusterRuntime.ClusterGroupState clusterState,
        ThreadBlock[] clusterBlocks,
        int localIndex,
        int blockRankInCluster,
        uint3 clusterOffset,
        uint3 blockIdx,
        int sharedBytes,
        int threadCount,
        int globalThreadOffset)
    {
        Runtime = runtime;
        ClusterState = clusterState;
        ClusterBlocks = clusterBlocks;
        LocalIndex = localIndex;
        BlockRankInCluster = blockRankInCluster;
        ClusterOffset = clusterOffset;
        BlockIdx = blockIdx;
        Shared = new SharedArea(sharedBytes);
        ThreadCount = threadCount;

        var block = runtime.BlockDim;
        _threads = new CudaThread[threadCount];
        for (var i = 0; i < _threads.Length; i++)
        {
            var index = (uint)i;
            var threadIdx = new uint3
            {
                x = index % block.x,
                y = index / block.x % block.y,
                z = index / block.x / block.y,
            };
            _threads[i] = new CudaThread(this, i, threadIdx, globalThreadOffset + i);
        }

        var warps = (_threads.Length + WarpSize - 1) / WarpSize;
        _liveLanes = new uint[warps];
        _waitingLanes = new uint[warps];
        _warpMeetings = [.. Enumerable.Range(0, warps).Select(_ => new List<WarpMeeting>())];
        _coalescedMeetings = [.. Enumerable.Range(0, warps).Select(_ => new List<ClusterRuntime.CoalescedMeeting>())];

        ReviveThreads();
    }

    public ClusterRuntime Runtime { get; }

    public ClusterRuntime.ClusterGroupState ClusterState { get; }

    public ThreadBlock[] ClusterBlocks { get; }

    public int LocalIndex { get; }

    public int BlockRankInCluster { get; }

    public uint3 ClusterOffset { get; }

    public dim3 GridDim => Runtime.GridDim;

    public dim3 BlockDim => Runtime.BlockDim;

    /// <summary>Gets blockIdx of the block that runs now.</summary>
    public uint3 BlockIdx { get; private set; }

    public SharedArea Shared { get; }

    public int ThreadCount { get; }

    public int LiveCount => _live;

    public static int ComputeThreadCount(dim3 block) =>
        checked((int)((ulong)block.x * block.y * block.z));

    public static void Run(dim3 grid, dim3 block, int sharedBytes, Action kernel) =>
        ClusterRuntime.Run(grid, block, sharedBytes, kernel, cluster: null, isCooperative: false);

    public void CopyThreadsTo(CudaThread[] destination, int offset) =>
        _threads.CopyTo(destination, offset);

    /// <summary>Ends a thread's wait or spin when the launch has failed elsewhere.</summary>
    public void ThrowIfStopped() => Runtime.ThrowIfStopped();

    /// <summary>Aborts the launch and wakes every waiting thread so all of them exit.</summary>
    public void Trap(CudaThread thread) => Runtime.Trap(this, thread);

    /// <summary>The lanes of a warp whose threads haven't finished.</summary>
    public uint LiveLanes(int warp) => Volatile.Read(ref _liveLanes[warp]);

    public uint WaitingLanes(int warp) => _waitingLanes[warp];

    public void SetWaitingLane(CudaThread thread) => _waitingLanes[thread.Warp] |= 1u << thread.Lane;

    public void ClearWaitingLane(CudaThread thread) => _waitingLanes[thread.Warp] &= ~(1u << thread.Lane);

    public List<ClusterRuntime.CoalescedMeeting> CoalescedMeetings(int warp) => _coalescedMeetings[warp];

    /// <summary>Waits until every thread of the block that hasn't finished is in the same call.</summary>
    public BlockMeeting MeetBlock(CudaThread thread, string call, bool predicate)
    {
        BlockMeeting meeting;
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            meeting = _blockMeeting ??= new BlockMeeting(call);
            if (!string.Equals(meeting.Call, call, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"{call} meets {meeting.Call}: all threads of a block have to reach the same call.");
            }

            meeting.Nonzero += predicate ? 1 : 0;
            Runtime.Join(thread, meeting);
            CompleteBlockMeeting();
            Runtime.CompleteCoalescedMeetings(this, thread.Warp);
            Runtime.StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
        return meeting;
    }

    /// <summary>Waits until every lane of the mask whose thread hasn't finished is in the same call.</summary>
    public WarpExchange<T> MeetWarp<T>(CudaThread thread, string call, uint mask, T value)
        where T : unmanaged
    {
        WarpExchange<T> exchange;
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            var bit = 1u << thread.Lane;
            if ((mask & bit) == 0)
            {
                throw new InvalidOperationException(
                    $"{call}: lane {thread.Lane} calls with mask 0x{mask:X8}, which doesn't name it.");
            }

            // Meetings of one warp with overlapping masks may wait side by side: lanes that the others already
            // wait for in a later call can be in an earlier one of their own. Those that can't complete at all
            // end as a deadlock.
            var pending = _warpMeetings[thread.Warp];
            var joined = pending.OfType<WarpExchange<T>>().FirstOrDefault(other =>
                other.Mask == mask && string.Equals(other.Call, call, StringComparison.Ordinal));
            if (joined is null)
            {
                joined = new WarpExchange<T>(call, mask);
                pending.Add(joined);
            }

            exchange = joined;
            exchange.Lanes |= bit;
            exchange.Values[thread.Lane] = value;
            Runtime.Join(thread, exchange);
            CompleteWarpMeeting(thread.Warp, exchange);
            Runtime.CompleteCoalescedMeetings(this, thread.Warp);
            Runtime.StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
        return exchange;
    }

    public long ArriveBlock(CudaThread thread)
    {
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            if (thread.HasPendingBlockArrive)
            {
                throw new InvalidOperationException(
                    "thread_block.barrier_arrive cannot be called again before waiting on the previous arrival token.");
            }

            thread.HasPendingBlockArrive = true;
            var round = ++thread.BlockArriveCount;
            CompleteArrivalWaiters();
            return round;
        }
    }

    public void WaitBlock(CudaThread thread, long round, int ownerId, int waveId, string call)
    {
        var mustWait = false;
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            if (round <= 0
                || ownerId != thread.GlobalId
                || waveId != Runtime.WaveId
                || !thread.HasPendingBlockArrive
                || thread.BlockArriveCount != round)
            {
                throw new InvalidOperationException(
                    $"Invalid or already consumed thread_block.arrival_token passed to {call}.");
            }

            thread.HasPendingBlockArrive = false;
            if (round > MinLiveBlockArrival())
            {
                var meeting = new ClusterRuntime.ArrivalWaitMeeting(call, round, this);
                _blockWaiters.Add(meeting);
                Runtime.Join(thread, meeting);
                Runtime.CompleteCoalescedMeetings(this, thread.Warp);
                Runtime.StopIfDeadlocked();
                mustWait = true;
            }
        }

        if (mustWait)
        {
            thread.Wait();
            ThrowIfStopped();
        }
    }

    public ClusterRuntime.SubGroupExchange<T> MeetSubGroup<T>(
        CudaThread thread,
        string call,
        GroupKey key,
        int rank,
        int memberCount,
        T value,
        bool recordValue = true)
    {
        ClusterRuntime.SubGroupExchange<T> exchange;
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            exchange = ClusterRuntime.GetOrCreateExchange<T>(_subGroupMeetings, call, key, memberCount);
            if (key.Kind == GroupKind.Coalesced)
            {
                exchange.Lanes |= 1u << thread.Lane;
            }

            if (recordValue)
            {
                exchange.Record(rank, value);
            }

            Runtime.Join(thread, exchange);
            CompleteSubGroupMeetings();
            Runtime.CompleteCoalescedMeetings(this, thread.Warp);
            Runtime.StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
        return exchange;
    }

    public (ClusterRuntime.MemcpyMeeting Meeting, bool ShouldCopy) EnterSubGroupMemcpy(
        GroupKey key,
        int memberCount,
        nint dst,
        nint src,
        nuint bytes)
    {
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            var meeting = ClusterRuntime.GetOrCreateMemcpy(
                _subGroupMeetings, "cooperative_groups::memcpy_async", key, memberCount);
            var shouldCopy = bytes > 0 && meeting.Seen.Add((dst, src, bytes));
            return (meeting, shouldCopy);
        }
    }

    public void JoinSubGroupMemcpy(CudaThread thread, ClusterRuntime.MemcpyMeeting meeting)
    {
        lock (Runtime.Gate)
        {
            ThrowIfStopped();
            if (meeting.Key.Kind == GroupKind.Coalesced)
            {
                meeting.Lanes |= 1u << thread.Lane;
            }

            Runtime.Join(thread, meeting);
            CompleteSubGroupMeetings();
            Runtime.CompleteCoalescedMeetings(this, thread.Warp);
            Runtime.StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
    }

    public void MarkThreadExited(CudaThread thread)
    {
        _live--;
        thread.IsLive = false;
        var bit = ~(1u << thread.Lane);
        _liveLanes[thread.Warp] &= bit;
        _waitingLanes[thread.Warp] &= bit;
    }

    public void CompleteBlockMeeting()
    {
        if (_blockMeeting is { } meeting && meeting.Arrived.Count == _live)
        {
            _blockMeeting = null;
            Runtime.CompleteWaiting(meeting.Arrived);
        }
    }

    public void CompleteWarpMeetings(int warp)
    {
        var pending = _warpMeetings[warp];
        for (var i = pending.Count - 1; i >= 0; i--)
        {
            CompleteWarpMeeting(warp, pending[i]);
        }
    }

    public void CompleteSubGroupMeetings()
    {
        for (var i = _subGroupMeetings.Count - 1; i >= 0; i--)
        {
            var meeting = _subGroupMeetings[i];
            var ready = meeting.Key.Kind switch
            {
                GroupKind.Block => meeting.Arrived.Count == _live,
                GroupKind.Tile => meeting.Arrived.Count == CountLiveInRange(meeting.Key.Start, (int)meeting.Key.MaskOrSize),
                GroupKind.Coalesced => meeting.Lanes == (meeting.Key.MaskOrSize & _liveLanes[meeting.Key.Warp]),
                _ => false,
            };

            if (ready)
            {
                _subGroupMeetings.RemoveAt(i);
                Runtime.CompleteWaiting(meeting.Arrived);
            }
        }
    }

    public void CompleteArrivalWaiters() =>
        Runtime.CompleteArrivalList(_blockWaiters, MinLiveBlockArrival());

    public long MinLiveClusterArrival()
    {
        var min = long.MaxValue;
        foreach (var thread in _threads)
        {
            if (thread.IsLive && thread.ClusterArriveCount < min)
            {
                min = thread.ClusterArriveCount;
            }
        }

        return min;
    }

    public void ResetForWave(uint3 nextBlockIdx)
    {
        BlockIdx = nextBlockIdx;
        Shared.StartBlock();
        _blockMeeting = null;
        _subGroupMeetings.Clear();
        _blockWaiters.Clear();
        foreach (var list in _warpMeetings)
        {
            list.Clear();
        }

        foreach (var list in _coalescedMeetings)
        {
            list.Clear();
        }

        Array.Clear(_waitingLanes);
        ReviveThreads();
    }

    public List<string> DescribeWaits()
    {
        var waits = new List<string>();
        if (_blockMeeting is { } block)
        {
            waits.Add($"{block.Arrived.Count} thread(s) in {block.Call}");
        }

        foreach (ref var waiter in CollectionsMarshal.AsSpan(_blockWaiters))
        {
            waits.Add($"{waiter.Arrived.Count} thread(s) in {waiter.Call}");
        }

        for (var warp = 0; warp < _warpMeetings.Length; warp++)
        {
            waits.AddRange(_warpMeetings[warp].Select(meeting =>
                $"lanes 0x{meeting.Lanes:X8} of warp {warp} in {meeting.Call} " +
                $"with mask 0x{meeting.Mask:X8}"));
        }

        for (var warp = 0; warp < _coalescedMeetings.Length; warp++)
        {
            waits.AddRange(_coalescedMeetings[warp].Select(meeting =>
                $"lanes 0x{meeting.Lanes:X8} of warp {warp} in coalesced_threads"));
        }

        waits.AddRange(_subGroupMeetings.Select(meeting =>
            $"{meeting.Arrived.Count} thread(s) in {meeting.Call}"));
        return waits;
    }

    public void Dispose()
    {
        foreach (var thread in _threads)
        {
            thread.Dispose();
        }
    }

    private void CompleteWarpMeeting(int warp, WarpMeeting meeting)
    {
        if (meeting.Lanes == (meeting.Mask & _liveLanes[warp]))
        {
            _warpMeetings[warp].Remove(meeting);
            Runtime.CompleteWaiting(meeting.Arrived);
        }
    }

    private void ReviveThreads()
    {
        _live = _threads.Length;
        foreach (var thread in _threads)
        {
            thread.ResetForWave();
            _liveLanes[thread.Warp] |= 1u << thread.Lane;
        }
    }

    private int CountLiveInRange(int start, int size)
    {
        var count = 0;
        foreach (ref var thread in _threads.AsSpan(start, size))
        {
            if (thread.IsLive)
            {
                count++;
            }
        }

        return count;
    }

    private long MinLiveBlockArrival()
    {
        var min = long.MaxValue;
        foreach (var thread in _threads)
        {
            if (thread.IsLive && thread.BlockArriveCount < min)
            {
                min = thread.BlockArriveCount;
            }
        }

        return min;
    }
}
