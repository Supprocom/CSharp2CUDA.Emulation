namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Holds the state of one thread block inside a <see cref="ClusterRuntime"/>: its threads, shared memory,
/// block barrier, warp meetings, and sub-group meetings.
/// </summary>
internal sealed class ThreadBlock
{
    // A warp has a thread for every bit of a mask.
    public const int WarpSize = sizeof(uint) * 8;

    private readonly List<WarpMeeting>[] _warpMeetings;
    private readonly List<ClusterRuntime.CoalescedMeeting>[] _coalescedMeetings;
    private readonly uint[] _liveLanes;
    private readonly uint[] _waitingLanes;
    private BlockMeeting? _blockMeeting;

    public ThreadBlock(
        ClusterRuntime runtime,
        GroupMeetings cluster,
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
        Cluster = cluster;
        Group = new GroupMeetings(runtime, "thread_block", GroupLevel.Block);
        ClusterBlocks = clusterBlocks;
        LocalIndex = localIndex;
        BlockRankInCluster = blockRankInCluster;
        ClusterOffset = clusterOffset;
        BlockIdx = blockIdx;
        Shared = new SharedArea(sharedBytes);
        Barriers = new BlockBarriers(runtime);
        ThreadCount = threadCount;

        var block = runtime.BlockDim;
        for (var i = 0; i < threadCount; i++)
        {
            var index = (uint)i;
            var threadIdx = new uint3
            {
                x = index % block.x,
                y = index / block.x % block.y,
                z = index / block.x / block.y,
            };
            Group.Members.Add(new CudaThread(this, i, threadIdx, globalThreadOffset + i));
        }

        var warps = (threadCount + WarpSize - 1) / WarpSize;
        _liveLanes = new uint[warps];
        _waitingLanes = new uint[warps];
        _warpMeetings = [.. Enumerable.Range(0, warps).Select(_ => new List<WarpMeeting>())];
        _coalescedMeetings = [.. Enumerable.Range(0, warps).Select(_ => new List<ClusterRuntime.CoalescedMeeting>())];

        ReviveThreads();
    }

    public ClusterRuntime Runtime { get; }

    /// <summary>Gets the barrier and the collective calls of the block and of the groups inside it.</summary>
    public GroupMeetings Group { get; }

    /// <summary>Gets the barrier and the collective calls of the cluster that the block belongs to.</summary>
    public GroupMeetings Cluster { get; }

    public ThreadBlock[] ClusterBlocks { get; }

    public int LocalIndex { get; }

    public int BlockRankInCluster { get; }

    public uint3 ClusterOffset { get; }

    public dim3 GridDim => Runtime.GridDim;

    public dim3 BlockDim => Runtime.BlockDim;

    /// <summary>Gets blockIdx of the block that runs now.</summary>
    public uint3 BlockIdx { get; private set; }

    public SharedArea Shared { get; }

    /// <summary>Gets the <see cref="__mbarrier_t"/> objects in the block's shared memory.</summary>
    public BlockBarriers Barriers { get; }

    /// <summary>Gets the pipelines of the block. A pipeline's number is its place in the list, from 1.</summary>
    public List<PipelineSharedRuntime> Pipelines { get; } = [];

    public int ThreadCount { get; }

    public static int ComputeThreadCount(dim3 block) =>
        checked((int)((ulong)block.x * block.y * block.z));

    public static void Run(dim3 grid, dim3 block, int sharedBytes, Action kernel) =>
        ClusterRuntime.Run(grid, block, sharedBytes, kernel, cluster: null, isCooperative: false);

    /// <summary>Ends a thread's wait or spin when the launch has failed elsewhere.</summary>
    public void ThrowIfStopped() => Runtime.ThrowIfStopped();

    /// <summary>Aborts the launch and wakes every waiting thread so all of them exit.</summary>
    public void Trap(CudaThread thread) => Runtime.Trap(this, thread);

    /// <summary>The lanes of a warp whose threads haven't finished.</summary>
    public uint LiveLanes(int warp) => Volatile.Read(ref _liveLanes[warp]);

    public int WarpCount => _liveLanes.Length;

    public uint WaitingLanes(int warp) => _waitingLanes[warp];

    public void SetWaitingLane(CudaThread thread) => _waitingLanes[thread.Warp] |= 1u << thread.Lane;

    public void ClearWaitingLane(CudaThread thread) => _waitingLanes[thread.Warp] &= ~(1u << thread.Lane);

    public List<ClusterRuntime.CoalescedMeeting> CoalescedMeetings(int warp) => _coalescedMeetings[warp];

    /// <summary>Waits until every thread of the block that hasn't finished is in the same call.</summary>
    public BlockMeeting MeetBlock(CudaThread thread, string call, bool predicate) =>
        Runtime.Meet(
            thread,
            () =>
            {
                var meeting = _blockMeeting ??= new BlockMeeting(call);
                if (!string.Equals(meeting.Call, call, StringComparison.Ordinal))
                {
                    throw new InvalidOperationException(
                        $"{call} meets {meeting.Call}: all threads of a block have to reach the same call.");
                }

                meeting.Nonzero += predicate ? 1 : 0;
                return meeting;
            },
            _ => CompleteBlockMeeting());

    /// <summary>Waits until every lane of the mask whose thread hasn't finished is in the same call.</summary>
    public WarpExchange<T> MeetWarp<T>(CudaThread thread, string call, uint mask, T value)
        where T : unmanaged =>
        Runtime.Meet(
            thread,
            () =>
            {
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
                var exchange = pending.OfType<WarpExchange<T>>().FirstOrDefault(other =>
                    other.Mask == mask && string.Equals(other.Call, call, StringComparison.Ordinal));
                if (exchange is null)
                {
                    exchange = new WarpExchange<T>(call, mask);
                    pending.Add(exchange);
                }

                exchange.Lanes |= bit;
                exchange.Values[thread.Lane] = value;
                return exchange;
            },
            exchange => CompleteWarpMeeting(thread.Warp, exchange));

    public void MarkThreadExited(CudaThread thread)
    {
        thread.IsLive = false;
        var bit = ~(1u << thread.Lane);
        _liveLanes[thread.Warp] &= bit;
        _waitingLanes[thread.Warp] &= bit;
    }

    public void CompleteBlockMeeting()
    {
        if (_blockMeeting is { } meeting && meeting.Arrived.Count == Group.Live)
        {
            _blockMeeting = null;
            Runtime.CompleteWaiting(meeting);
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

    public void ResetForWave(uint3 nextBlockIdx)
    {
        BlockIdx = nextBlockIdx;
        Shared.StartBlock();
        Barriers.Clear();
        Pipelines.Clear();
        _blockMeeting = null;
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

        waits.AddRange(Group.DescribeBarrier(this));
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

        waits.AddRange(Group.DescribeCollectives(this));
        return waits;
    }

    private void CompleteWarpMeeting(int warp, WarpMeeting meeting)
    {
        if (meeting.Lanes == (meeting.Mask & _liveLanes[warp]))
        {
            _warpMeetings[warp].Remove(meeting);
            Runtime.CompleteWaiting(meeting);
        }
    }

    private void ReviveThreads()
    {
        Group.StartWave();
        foreach (var thread in Group.Members)
        {
            thread.ResetForWave();
            _liveLanes[thread.Warp] |= 1u << thread.Lane;
        }
    }
}
