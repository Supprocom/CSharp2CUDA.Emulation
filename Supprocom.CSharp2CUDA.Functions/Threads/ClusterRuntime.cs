using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Coordinates all blocks that run concurrently under a single lock: one block for a plain launch,
/// one cluster's blocks for a cluster launch, or every block of the grid for a cooperative launch.
/// </summary>
internal sealed class ClusterRuntime
{
    // UGG override: UGG7001
    // Why: CUDA defines 8 blocks as the portable maximum thread block cluster size across architectures.
    public const ulong PortableMaxClusterSize = 8;

    // UGG override: UGG7001
    // Why: Hopper and Blackwell allow non-portable cluster sizes up to 16 blocks when enabled via cudaFuncAttributeNonPortableClusterSizeAllowed.
    public const ulong NonPortableMaxClusterSize = 16;

    private const int SpinLimit = 1000;

    private static readonly ConcurrentDictionary<MethodInfo, bool> NonPortableClusterAllowed = new();

    private readonly Meeting _nextWave = new("the next wave");
    private readonly ClusterGroupState[] _clusterStates;
    private readonly CudaThread[] _allThreads;
    private readonly Action _kernel;
    private readonly List<ArrivalWaitMeeting> _gridWaiters = [];
    private readonly List<SubGroupMeeting> _gridMeetings = [];
    private readonly List<Condition> _conditions = [];
    private Exception? _failure;
    private int _live;
    private int _waiting;
    private int _waitingForOutside;
    private bool _finished;
    private long _missRound = 1;
    private int _missed;
    private int _roundsWithoutProgress;
    private int _roundsOfEndlessSpins;
    private bool _roundMayGiveUp;

    private ClusterRuntime(
        dim3 grid,
        dim3 block,
        dim3 cluster,
        int sharedBytes,
        Action kernel,
        bool isCooperative)
    {
        GridDim = grid;
        BlockDim = block;
        ClusterDim = cluster;
        DimClusters = new dim3(grid.x / cluster.x, grid.y / cluster.y, grid.z / cluster.z);
        IsCooperative = isCooperative;
        _kernel = kernel;

        var threadCount = ThreadBlock.ComputeThreadCount(block);
        var clusterSize = checked((int)((ulong)cluster.x * cluster.y * cluster.z));
        var blockCount = isCooperative
            ? checked((int)((ulong)grid.x * grid.y * grid.z))
            : clusterSize;
        var clusterCount = isCooperative
            ? checked((int)((ulong)DimClusters.x * DimClusters.y * DimClusters.z))
            : 1;
        var totalThreads = checked((int)((ulong)blockCount * (ulong)threadCount));

        Blocks = new ThreadBlock[blockCount];
        _clusterStates = new ClusterGroupState[clusterCount];
        _allThreads = new CudaThread[totalThreads];

        BuildTopology(grid, cluster, sharedBytes, threadCount, clusterSize, isCooperative);
        _live = totalThreads;
    }

    public object Gate { get; } = new();

    public dim3 GridDim { get; }

    public dim3 BlockDim { get; }

    public dim3 ClusterDim { get; }

    public dim3 DimClusters { get; }

    public uint3 ClusterIdx { get; private set; }

    public bool IsCooperative { get; }

    public ThreadBlock[] Blocks { get; }

    public int WaveId { get; private set; }

    public int LiveCount => _live;

    public static void SetNonPortableClusterSizeAllowed(MethodInfo method, bool allowed) =>
        NonPortableClusterAllowed[method] = allowed;

    public static void Run(
        dim3 grid,
        dim3 block,
        int sharedBytes,
        Action kernel,
        dim3? cluster,
        bool isCooperative)
    {
        Accept(grid, nameof(grid));
        Accept(block, nameof(block));
        var resolvedCluster = ResolveCluster(grid, kernel.Method, cluster);
        var launch = new ClusterRuntime(grid, block, resolvedCluster, sharedBytes, kernel, isCooperative);
        launch.RunThreads();
        if (launch._failure is { } failure)
        {
            ExceptionDispatchInfo.Throw(failure);
        }
    }

    public void ThrowIfStopped()
    {
        if (Volatile.Read(ref _failure) is not null)
        {
            throw new OperationCanceledException("The launch stopped because of an error in one of its threads.");
        }
    }

    public void Trap(ThreadBlock block, CudaThread thread)
    {
        var error = new InvalidOperationException(
            $"Kernel aborted by __trap() in block ({block.BlockIdx.x}, {block.BlockIdx.y}, {block.BlockIdx.z}), " +
            $"thread ({thread.ThreadIdx.x}, {thread.ThreadIdx.y}, {thread.ThreadIdx.z}).");
        Stop(error);
        throw error;
    }

    public void Join(CudaThread thread, Meeting meeting)
    {
        thread.WaitsFor = meeting;
        thread.Block.SetWaitingLane(thread);
        meeting.Arrived.Add(thread);
        CountWaiting(meeting.EndsBy, 1);
    }

    // A thread that is about to miss again is counted by CountMiss, and its wait is no progress.
    private void CountWaiting(EndsBy endsBy, int threads)
    {
        if (endsBy != EndsBy.Miss)
        {
            _waiting += threads;
            _waitingForOutside += endsBy == EndsBy.Outside ? threads : 0;
            CountProgress();
        }
    }

    public static void Wake(CudaThread thread)
    {
        thread.Leave();
        thread.Signal();
    }

    public void CompleteWaiting(Meeting meeting)
    {
        CountWaiting(meeting.EndsBy, -meeting.Arrived.Count);
        foreach (ref var thread in CollectionsMarshal.AsSpan(meeting.Arrived))
        {
            Wake(thread);
        }
    }

    /// <summary>Joins a meeting and waits until it's complete.</summary>
    /// <param name="thread">The calling thread.</param>
    /// <param name="enter">Finds or creates the meeting and records what the thread brings. It runs under the lock.</param>
    /// <param name="complete">Completes the meeting if everybody has arrived. It runs under the lock.</param>
    public T Meet<T>(CudaThread thread, Func<T> enter, Action<T> complete)
        where T : Meeting
    {
        T meeting;
        lock (Gate)
        {
            ThrowIfStopped();
            meeting = enter();
            Join(thread, meeting);
            complete(meeting);
            CompleteCoalescedMeetings(thread.Block, thread.Warp);
            StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
        return meeting;
    }

    /// <summary>The whole milliseconds that <see cref="Wait"/> waits at most. A longer time than fits never ends.</summary>
    public static int ToMilliseconds(TimeSpan time) =>
        time <= TimeSpan.Zero ? 0
        : time.TotalMilliseconds > int.MaxValue ? Timeout.Infinite
        : (int)Math.Ceiling(time.TotalMilliseconds);

    /// <summary>
    /// Waits until <paramref name="ready"/> holds or the time is over, and returns whether it does.
    /// It's called again after every <see cref="Progress"/>.
    /// </summary>
    public bool Wait(
        CudaThread thread,
        string call,
        Func<bool> ready,
        EndsBy endsBy = EndsBy.Launch,
        int milliseconds = Timeout.Infinite)
    {
        Condition condition;
        lock (Gate)
        {
            ThrowIfStopped();
            if (ready())
            {
                return true;
            }

            condition = new Condition(call, ready, endsBy);
            _conditions.Add(condition);
            Join(thread, condition);
            CompleteCoalescedMeetings(thread.Block, thread.Warp);
            StopIfDeadlocked();
        }

        if (!thread.Wait(milliseconds))
        {
            lock (Gate)
            {
                if (_conditions.Remove(condition))
                {
                    CountWaiting(endsBy, -1);
                    thread.Leave();
                    return false;
                }
            }

            // It became ready, or the launch stopped, just after the time was over.
            thread.Wait();
        }

        ThrowIfStopped();
        return true;
    }

    /// <summary>Notes, under the lock, that something changed that no thread waits for yet.</summary>
    public void CountProgress()
    {
        _missRound++;
        _missed = 0;
        _roundsWithoutProgress = 0;
        _roundsOfEndlessSpins = 0;
        _roundMayGiveUp = false;
    }

    /// <summary>Wakes, under the lock, every thread whose condition holds now, the longest waiting first.</summary>
    public void Progress()
    {
        CountProgress();
        WakeReady();
    }

    private void WakeReady() =>
        _ = _conditions.RemoveAll(condition =>
        {
            if (!condition.Ready())
            {
                return false;
            }

            CompleteWaiting(condition);
            return true;
        });

    /// <summary>
    /// Counts a call that came back without what it waits for. Once every unfinished thread waits or has made such
    /// a call, a new round starts, and after <see cref="SpinLimit"/> rounds in which nothing changed the launch is
    /// stopped. A thread that does anything else holds the round up, however often the others call.
    /// </summary>
    /// <remarks>
    /// A caller passes <see cref="EndsBy.Outside"/> for a call whose loop may give up by itself after any number of
    /// tries. Such a spin releases the lanes that wait in coalesced_threads, but the launch is stopped only after
    /// <see cref="SpinLimit"/> rounds in a row without such a call.
    /// </remarks>
    public void CountMiss(CudaThread thread, string call, EndsBy endsBy)
    {
        var mayGiveUp = endsBy == EndsBy.Outside;
        if (thread.MissRound != Volatile.Read(ref _missRound) || (mayGiveUp && !Volatile.Read(ref _roundMayGiveUp)))
        {
            lock (Gate)
            {
                _roundMayGiveUp |= mayGiveUp;
                if (thread.MissRound != _missRound)
                {
                    thread.MissRound = _missRound;
                    _missed++;
                    EndRoundIfEveryThreadMissed(call);
                }
            }
        }

        ThrowIfStopped();
    }

    private void EndRoundIfEveryThreadMissed(string call)
    {
        if (_missed + _waiting != _live || _failure is not null)
        {
            return;
        }

        _missRound++;
        _missed = 0;
        _roundsOfEndlessSpins = _roundMayGiveUp ? 0 : _roundsOfEndlessSpins + 1;
        _roundMayGiveUp = false;
        if (++_roundsWithoutProgress == SpinLimit && ReleaseCoalescedMeetings())
        {
            return;
        }

        if (_roundsOfEndlessSpins == SpinLimit && _waitingForOutside == 0)
        {
            Stop(BuildDeadlock($"every other thread spins on {call}, {SpinLimit} times without progress"));
        }
    }

    public void CompleteCoalescedMeetings(ThreadBlock block, int warp)
    {
        var live = block.LiveLanes(warp);
        if ((block.WaitingLanes(warp) & live) == live)
        {
            _ = ReleaseCoalescedMeetings(block.CoalescedMeetings(warp));
        }
    }

    // coalesced_threads gives the lanes that run together. When the other lanes only spin, those are the lanes that
    // have called it.
    private bool ReleaseCoalescedMeetings()
    {
        var released = false;
        foreach (var block in Blocks)
        {
            for (var warp = 0; warp < block.WarpCount; warp++)
            {
                released |= ReleaseCoalescedMeetings(block.CoalescedMeetings(warp));
            }
        }

        return released;
    }

    private bool ReleaseCoalescedMeetings(List<CoalescedMeeting> pending)
    {
        foreach (ref var meeting in CollectionsMarshal.AsSpan(pending))
        {
            meeting.ResultMask = meeting.Lanes;
            CompleteWaiting(meeting);
        }

        var released = pending.Count > 0;
        pending.Clear();
        return released;
    }

    public uint MeetCoalesced(CudaThread thread, string file, int line) =>
        Meet(
            thread,
            () =>
            {
                var pending = thread.Block.CoalescedMeetings(thread.Warp);
                var meeting = pending.Find(other =>
                    other.Line == line && string.Equals(other.File, file, StringComparison.Ordinal));
                if (meeting is null)
                {
                    meeting = new CoalescedMeeting(file, line);
                    pending.Add(meeting);
                }

                meeting.Lanes |= 1u << thread.Lane;
                return meeting;
            },
            static _ => { }).ResultMask;

    public long ArriveGrid(CudaThread thread)
    {
        lock (Gate)
        {
            ThrowIfStopped();
            if (!IsCooperative)
            {
                throw new InvalidOperationException(
                    "grid_group synchronization requires a launch via cudaLaunchCooperativeKernel.");
            }

            if (thread.HasPendingGridArrive)
            {
                throw new InvalidOperationException(
                    "grid_group.barrier_arrive cannot be called again before waiting on the previous arrival token.");
            }

            thread.HasPendingGridArrive = true;
            var round = ++thread.GridArriveCount;
            CompleteGridWaiters();
            return round;
        }
    }

    public void WaitGrid(CudaThread thread, long round, int ownerId, int waveId, string call)
    {
        lock (Gate)
        {
            ThrowIfStopped();
            if (!IsCooperative)
            {
                throw new InvalidOperationException(
                    "grid_group synchronization requires a launch via cudaLaunchCooperativeKernel.");
            }

            if (round <= 0
                || ownerId != thread.GlobalId
                || waveId != WaveId
                || !thread.HasPendingGridArrive
                || thread.GridArriveCount != round)
            {
                throw new InvalidOperationException(
                    $"Invalid or already consumed grid_group.arrival_token passed to {call}.");
            }

            thread.HasPendingGridArrive = false;
        }

        WaitArrival(thread, _gridWaiters, call, round, CompleteGridWaiters);
    }

    /// <summary>Waits until every live thread that <paramref name="complete"/> looks at has arrived that often.</summary>
    public void WaitArrival(CudaThread thread, List<ArrivalWaitMeeting> waiters, string call, long round, Action complete) =>
        _ = Meet(
            thread,
            () =>
            {
                var meeting = new ArrivalWaitMeeting(call, round, thread.Block);
                waiters.Add(meeting);
                return meeting;
            },
            _ => complete());

    public void CompleteGridMeetings()
    {
        CompleteGridWaiters();
        for (var i = _gridMeetings.Count - 1; i >= 0; i--)
        {
            var meeting = _gridMeetings[i];
            if (meeting.Arrived.Count == _live)
            {
                _gridMeetings.RemoveAt(i);
                CompleteWaiting(meeting);
            }
        }
    }

    public SubGroupExchange<T> MeetGridExchange<T>(
        CudaThread thread,
        string call,
        GroupKey key,
        int rank,
        int memberCount,
        T value,
        bool recordValue = true)
    {
        if (!IsCooperative)
        {
            throw new InvalidOperationException(
                "grid_group collective operations require a launch via cudaLaunchCooperativeKernel.");
        }

        return MeetExchange(thread, _gridMeetings, call, key, rank, memberCount, value, recordValue, CompleteGridMeetings);
    }

    /// <summary>Brings a value to a meeting of a group of threads, and waits for the others.</summary>
    public SubGroupExchange<T> MeetExchange<T>(
        CudaThread thread,
        List<SubGroupMeeting> pending,
        string call,
        GroupKey key,
        int rank,
        int memberCount,
        T value,
        bool recordValue,
        Action complete) =>
        Meet(
            thread,
            () =>
            {
                var exchange = GetOrCreateExchange<T>(pending, call, key, memberCount);
                exchange.Lanes |= key.Kind == GroupKind.Coalesced ? 1u << thread.Lane : 0;
                if (recordValue)
                {
                    exchange.Record(rank, value);
                }

                return exchange;
            },
            _ => complete());

    /// <summary>Waits until every thread of the group has issued the same copy.</summary>
    public void JoinMemcpy(CudaThread thread, MemcpyMeeting meeting, Action complete) =>
        _ = Meet(
            thread,
            () =>
            {
                meeting.Lanes |= meeting.Key.Kind == GroupKind.Coalesced ? 1u << thread.Lane : 0;
                return meeting;
            },
            _ => complete());

    public (MemcpyMeeting Meeting, bool ShouldCopy) EnterGridMemcpy(
        GroupKey key,
        int memberCount,
        nint dst,
        nint src,
        nuint bytes)
    {
        if (!IsCooperative)
        {
            throw new InvalidOperationException(
                "grid_group.memcpy_async requires a launch via cudaLaunchCooperativeKernel.");
        }

        lock (Gate)
        {
            ThrowIfStopped();
            var meeting = GetOrCreateMemcpy(_gridMeetings, "cooperative_groups::memcpy_async", key, memberCount);
            var shouldCopy = bytes > 0 && meeting.Seen.Add((dst, src, bytes));
            return (meeting, shouldCopy);
        }
    }

    public void JoinGridMemcpy(CudaThread thread, MemcpyMeeting meeting) =>
        JoinMemcpy(thread, meeting, CompleteGridMeetings);

    public void CompleteArrivalList(List<ArrivalWaitMeeting> waiters, long minArrival)
    {
        for (var i = waiters.Count - 1; i >= 0; i--)
        {
            var waiter = waiters[i];
            if (waiter.TargetRound <= minArrival)
            {
                waiters.RemoveAt(i);
                CompleteWaiting(waiter);
            }
        }
    }

    public void StopIfDeadlocked()
    {
        if (_live <= 0 || _waiting != _live || _waitingForOutside != 0 || _failure is not null)
        {
            return;
        }

        Stop(BuildDeadlock(spins: null));
    }

    private InvalidOperationException BuildDeadlock(string? spins)
    {
        // UGG override: UGG7001
        // Why: a single-block deadlock formats a simpler diagnostic message than a multi-block deadlock.
        if (Blocks is not [var block])
        {
            return BuildMultiBlockDeadlock(spins);
        }

        var waits = CollectBlockWaits(block);
        if (spins is not null)
        {
            waits.Add(spins);
        }

        return new InvalidOperationException(
            $"Deadlock in block ({block.BlockIdx.x}, {block.BlockIdx.y}, {block.BlockIdx.z}): " +
            $"every thread that hasn't finished waits, and no call can complete: {string.Join("; ", waits)}.");
    }

    private InvalidOperationException BuildMultiBlockDeadlock(string? spins)
    {
        var blockTexts = new List<string>();
        foreach (var block in Blocks)
        {
            var waits = CollectBlockWaits(block);
            if (waits.Count > 0)
            {
                blockTexts.Add(
                    $"block ({block.BlockIdx.x}, {block.BlockIdx.y}, {block.BlockIdx.z}): {string.Join("; ", waits)}");
            }
        }

        if (spins is not null)
        {
            blockTexts.Add(spins);
        }

        var scope = IsCooperative
            ? "cooperative grid"
            : $"cluster ({ClusterIdx.x}, {ClusterIdx.y}, {ClusterIdx.z})";
        return new InvalidOperationException(
            $"Deadlock in {scope}: every thread that hasn't finished waits, " +
            $"and no call can complete: {string.Join(" | ", blockTexts)}.");
    }

    private List<string> CollectBlockWaits(ThreadBlock block)
    {
        var waits = block.DescribeWaits();
        waits.AddRange(block.ClusterState.DescribeWaitsFor(block));
        var gridWait = DescribeGridWaitsFor(block);
        if (gridWait is not null)
        {
            waits.Add(gridWait);
        }

        waits.AddRange(_conditions
            .Where(condition => condition.Arrived is [var thread] && thread.Block == block)
            .CountBy(static condition => condition.Call, StringComparer.Ordinal)
            .Select(static entry => $"{entry.Value} thread(s) in {entry.Key}"));

        return waits;
    }

    public void Stop(Exception exception)
    {
        lock (Gate)
        {
            if (_failure is not null)
            {
                return;
            }

            Volatile.Write(ref _failure, exception);
            foreach (var thread in _allThreads)
            {
                if (thread.WaitsFor is not null)
                {
                    Wake(thread);
                }
            }

            _conditions.Clear();
        }
    }

    public bool Exit(CudaThread thread)
    {
        lock (Gate)
        {
            if (_failure is not null)
            {
                return false;
            }

            var block = thread.Block;
            _live--;
            CountProgress();
            block.MarkThreadExited(thread);
            block.ClusterState.MarkThreadExited();

            block.CompleteBlockMeeting();
            block.CompleteWarpMeetings(thread.Warp);
            block.CompleteSubGroupMeetings();
            block.CompleteArrivalWaiters();
            block.ClusterState.CompleteMeetings();
            CompleteGridMeetings();
            CompleteCoalescedMeetings(block, thread.Warp);

            if (_live == 0)
            {
                StartNextWave();
                return !_finished;
            }

            thread.WaitsFor = _nextWave;
            _nextWave.Arrived.Add(thread);
            StopIfDeadlocked();
        }

        thread.Wait();
        return Volatile.Read(ref _failure) is null && !Volatile.Read(ref _finished);
    }

    internal static SubGroupExchange<T> GetOrCreateExchange<T>(
        List<SubGroupMeeting> pending,
        string call,
        GroupKey key,
        int memberCount)
    {
        for (var i = 0; i < pending.Count; i++)
        {
            if (pending[i] is SubGroupExchange<T> exchange
                && exchange.Key == key
                && string.Equals(exchange.Call, call, StringComparison.Ordinal))
            {
                return exchange;
            }
        }

        var created = new SubGroupExchange<T>(call, key, memberCount);
        pending.Add(created);
        return created;
    }

    internal static MemcpyMeeting GetOrCreateMemcpy(
        List<SubGroupMeeting> pending,
        string call,
        GroupKey key,
        int memberCount)
    {
        for (var i = 0; i < pending.Count; i++)
        {
            if (pending[i] is MemcpyMeeting meeting
                && meeting.Key == key
                && string.Equals(meeting.Call, call, StringComparison.Ordinal))
            {
                return meeting;
            }
        }

        var created = new MemcpyMeeting(call, key, memberCount);
        pending.Add(created);
        return created;
    }

    // CUDA rejects a launch with a component of 0, which is what default(dim3) has.
    private static void Accept(dim3 size, string parameter)
    {
        if (size.x == 0 || size.y == 0 || size.z == 0)
        {
            throw new ArgumentException(
                $"A grid or block can't have a component of 0: ({size.x}, {size.y}, {size.z}).", parameter);
        }
    }

    private static void AcceptCluster(dim3 cluster)
    {
        if (cluster.x == 0 || cluster.y == 0 || cluster.z == 0)
        {
            throw new ArgumentException(
                $"A cluster can't have a component of 0: ({cluster.x}, {cluster.y}, {cluster.z}).", nameof(cluster));
        }
    }

    private static dim3 ResolveCluster(dim3 grid, MethodInfo method, dim3? cluster)
    {
        var attribute = method.GetCustomAttribute<ClusterDimsAttribute>(inherit: false);
        var hasDynamicAttr = attribute is { X: 0, Y: 0, Z: 0 };
        var hasFixedAttr = attribute is not null && !hasDynamicAttr;

        dim3 resolved;
        if (cluster is { } given)
        {
            AcceptCluster(given);
            if (hasFixedAttr && attribute is { } fixedAttr
                && (given.x != fixedAttr.X || given.y != fixedAttr.Y || given.z != fixedAttr.Z))
            {
                throw new ArgumentException(
                    $"Launch cluster ({given.x}, {given.y}, {given.z}) does not match " +
                    $"[ClusterDims({fixedAttr.X}, {fixedAttr.Y}, {fixedAttr.Z})].",
                    nameof(cluster));
            }

            resolved = given;
        }
        else if (hasDynamicAttr)
        {
            throw new ArgumentException(
                "The kernel carries [ClusterDims] without fixed dimensions, so a cluster size must be supplied at launch.",
                nameof(cluster));
        }
        else if (attribute is { } fixedAttr)
        {
            resolved = new dim3(fixedAttr.X, fixedAttr.Y, fixedAttr.Z);
            AcceptCluster(resolved);
        }
        else
        {
            resolved = new dim3(1, 1, 1);
        }

        ValidateClusterBounds(grid, method, resolved);
        return resolved;
    }

    private static void ValidateClusterBounds(dim3 grid, MethodInfo method, dim3 cluster)
    {
        if (grid.x % cluster.x != 0 || grid.y % cluster.y != 0 || grid.z % cluster.z != 0)
        {
            throw new ArgumentException(
                $"Grid ({grid.x}, {grid.y}, {grid.z}) is not divisible by cluster ({cluster.x}, {cluster.y}, {cluster.z}).",
                nameof(cluster));
        }

        var clusterSize = (ulong)cluster.x * cluster.y * cluster.z;
        var maxClusterSize = NonPortableClusterAllowed.TryGetValue(method, out var allowed) && allowed
            ? NonPortableMaxClusterSize
            : PortableMaxClusterSize;
        if (clusterSize > maxClusterSize)
        {
            throw new ArgumentOutOfRangeException(
                nameof(cluster),
                cluster,
                $"Cluster size {clusterSize} exceeds the maximum of {maxClusterSize} blocks.");
        }
    }

    private void BuildTopology(
        dim3 grid,
        dim3 cluster,
        int sharedBytes,
        int threadCount,
        int clusterSize,
        bool isCooperative)
    {
        var clusterBlockArrays = new ThreadBlock[_clusterStates.Length][];
        for (var c = 0; c < _clusterStates.Length; c++)
        {
            var members = new ThreadBlock[clusterSize];
            clusterBlockArrays[c] = members;
            _clusterStates[c] = new ClusterGroupState(this, c, members, threadCount);
        }

        for (var i = 0; i < Blocks.Length; i++)
        {
            var (blockIdx, clusterLinear, localOffset) = ComputeBlockPlacement((uint)i, grid, cluster, isCooperative);
            var rank = (int)(localOffset.x + (cluster.x * (localOffset.y + (cluster.y * localOffset.z))));
            var globalOffset = i * threadCount;
            var block = new ThreadBlock(
                this,
                _clusterStates[clusterLinear],
                clusterBlockArrays[clusterLinear],
                i,
                rank,
                localOffset,
                blockIdx,
                sharedBytes,
                threadCount,
                globalOffset);
            Blocks[i] = block;
            clusterBlockArrays[clusterLinear][rank] = block;
            block.CopyThreadsTo(_allThreads, globalOffset);
        }
    }

    private (uint3 BlockIdx, int ClusterLinear, uint3 LocalOffset) ComputeBlockPlacement(
        uint index,
        dim3 grid,
        dim3 cluster,
        bool isCooperative)
    {
        if (!isCooperative)
        {
            var local = new uint3
            {
                x = index % cluster.x,
                y = index / cluster.x % cluster.y,
                z = index / cluster.x / cluster.y,
            };
            return (local, 0, local);
        }

        var blockIdx = new uint3
        {
            x = index % grid.x,
            y = index / grid.x % grid.y,
            z = index / grid.x / grid.y,
        };
        var cx = blockIdx.x / cluster.x;
        var cy = blockIdx.y / cluster.y;
        var cz = blockIdx.z / cluster.z;
        var clusterLinear = (int)(cx + (DimClusters.x * (cy + (DimClusters.y * cz))));
        var localOffset = new uint3
        {
            x = blockIdx.x % cluster.x,
            y = blockIdx.y % cluster.y,
            z = blockIdx.z % cluster.z,
        };
        return (blockIdx, clusterLinear, localOffset);
    }

    private void RunThreads()
    {
        // UGG override: UGG7001
        // Why: a single-thread launch has no peer threads to synchronize with and runs directly on the calling thread.
        if (_allThreads is [var single])
        {
            RunSingleThread(single);
            return;
        }

        CudaWorkerPool.Run(
            _allThreads,
            RunWaves,
            () => Stop(new InvalidOperationException("Not every thread of the block could be started.")));
    }

    private void RunSingleThread(CudaThread thread)
    {
        var previous = CudaThread.Running;
        CudaThread.Running = thread;
        try
        {
            while (!Volatile.Read(ref _finished))
            {
                var allocaMark = ThreadAlloca.PushAllocaFrame();
                try
                {
                    _kernel();
                }
                finally
                {
                    ThreadAlloca.PopAllocaFrame(allocaMark);
                }

                if (!Exit(thread))
                {
                    return;
                }
            }
        }
        catch (OperationCanceledException) when (_failure is not null)
        {
            // The launch throws the failure that stopped it.
        }
        finally
        {
            CudaThread.Running = previous;
        }
    }

    private void RunWaves(CudaThread thread)
    {
        CudaThread.Running = thread;
        try
        {
            while (!Volatile.Read(ref _finished))
            {
                var allocaMark = ThreadAlloca.PushAllocaFrame();
                try
                {
                    // A task run on this thread keeps what the kernel throws, for the launching thread to throw.
                    var run = new Task(_kernel);
                    run.RunSynchronously(TaskScheduler.Default);
                    if (run.Exception is { } thrown)
                    {
                        Stop(thrown.InnerExceptions[0]);
                    }
                }
                finally
                {
                    ThreadAlloca.PopAllocaFrame(allocaMark);
                }

                if (!Exit(thread))
                {
                    return;
                }
            }
        }
        finally
        {
            CudaThread.Running = null;
        }
    }

    private void StartNextWave()
    {
        if (IsCooperative)
        {
            Volatile.Write(ref _finished, true);
            WakeAll(_nextWave);
            return;
        }

        var (x, y, z) = (ClusterIdx.x + 1, ClusterIdx.y, ClusterIdx.z);
        if (x == DimClusters.x)
        {
            (x, y) = (0, y + 1);
        }

        if (y == DimClusters.y)
        {
            (y, z) = (0, z + 1);
        }

        Volatile.Write(ref _finished, z == DimClusters.z);
        if (!_finished)
        {
            ClusterIdx = new uint3 { x = x, y = y, z = z };
            WaveId++;
            foreach (var block in Blocks)
            {
                var local = block.ClusterOffset;
                block.ResetForWave(new uint3
                {
                    x = (x * ClusterDim.x) + local.x,
                    y = (y * ClusterDim.y) + local.y,
                    z = (z * ClusterDim.z) + local.z,
                });
            }

            foreach (var state in _clusterStates)
            {
                state.ResetWave();
            }

            _gridWaiters.Clear();
            _gridMeetings.Clear();
            _live = _allThreads.Length;
            (_waiting, _waitingForOutside) = (0, 0);
        }

        WakeAll(_nextWave);
    }

    private void WakeAll(Meeting meeting)
    {
        foreach (ref var thread in CollectionsMarshal.AsSpan(meeting.Arrived))
        {
            Wake(thread);
        }

        meeting.Arrived.Clear();
    }

    private void CompleteGridWaiters() =>
        CompleteArrivalList(_gridWaiters, MinLiveGridArrival());

    private long MinLiveGridArrival()
    {
        var min = long.MaxValue;
        foreach (var thread in _allThreads)
        {
            if (thread.IsLive && thread.GridArriveCount < min)
            {
                min = thread.GridArriveCount;
            }
        }

        return min;
    }

    private string? DescribeGridWaitsFor(ThreadBlock block)
    {
        var parts = new List<string>();
        foreach (ref var waiter in CollectionsMarshal.AsSpan(_gridWaiters))
        {
            if (waiter.Block == block)
            {
                parts.Add($"{waiter.Arrived.Count} thread(s) in {waiter.Call}");
            }
        }

        foreach (ref var meeting in CollectionsMarshal.AsSpan(_gridMeetings))
        {
            var count = meeting.Arrived.Count(t => t.Block == block);
            if (count > 0)
            {
                parts.Add($"{count} thread(s) in {meeting.Call}");
            }
        }

        return parts.Count > 0 ? string.Join("; ", parts) : null;
    }

    /// <summary>Per-cluster barrier and collective meeting state, synchronized by the runtime lock.</summary>
    internal sealed class ClusterGroupState(
        ClusterRuntime runtime,
        int clusterId,
        ThreadBlock[] blocks,
        int threadsPerBlock)
    {
        private readonly List<ArrivalWaitMeeting> _waiters = [];
        private readonly List<SubGroupMeeting> _meetings = [];
        private int _live = blocks.Length * threadsPerBlock;

        public int ClusterId { get; } = clusterId;

        public int LiveCount => _live;

        public void MarkThreadExited() => _live--;

        public void ResetWave()
        {
            _waiters.Clear();
            _meetings.Clear();
            _live = blocks.Length * threadsPerBlock;
        }

        public long Arrive(CudaThread thread)
        {
            lock (runtime.Gate)
            {
                runtime.ThrowIfStopped();
                if (thread.HasPendingClusterArrive)
                {
                    throw new InvalidOperationException(
                        "cluster_group.barrier_arrive cannot be called again before waiting on the previous arrival token.");
                }

                thread.HasPendingClusterArrive = true;
                var round = ++thread.ClusterArriveCount;
                CompleteWaiters();
                return round;
            }
        }

        public void Wait(CudaThread thread, long round, int ownerId, int waveId, string call)
        {
            lock (runtime.Gate)
            {
                runtime.ThrowIfStopped();
                if (round <= 0
                    || ownerId != thread.GlobalId
                    || waveId != runtime.WaveId
                    || !thread.HasPendingClusterArrive
                    || thread.ClusterArriveCount != round)
                {
                    throw new InvalidOperationException(
                        $"Invalid or already consumed cluster_group.arrival_token passed to {call}.");
                }

                thread.HasPendingClusterArrive = false;
            }

            runtime.WaitArrival(thread, _waiters, call, round, CompleteWaiters);
        }

        public void CompleteMeetings()
        {
            CompleteWaiters();
            for (var i = _meetings.Count - 1; i >= 0; i--)
            {
                var meeting = _meetings[i];
                if (meeting.Arrived.Count == _live)
                {
                    _meetings.RemoveAt(i);
                    runtime.CompleteWaiting(meeting);
                }
            }
        }

        public SubGroupExchange<T> MeetExchange<T>(
            CudaThread thread,
            string call,
            GroupKey key,
            int rank,
            int memberCount,
            T value,
            bool recordValue = true) =>
            runtime.MeetExchange(thread, _meetings, call, key, rank, memberCount, value, recordValue, CompleteMeetings);

        public (MemcpyMeeting Meeting, bool ShouldCopy) EnterMemcpy(
            GroupKey key,
            int memberCount,
            nint dst,
            nint src,
            nuint bytes)
        {
            lock (runtime.Gate)
            {
                runtime.ThrowIfStopped();
                var meeting = GetOrCreateMemcpy(_meetings, "cooperative_groups::memcpy_async", key, memberCount);
                var shouldCopy = bytes > 0 && meeting.Seen.Add((dst, src, bytes));
                return (meeting, shouldCopy);
            }
        }

        public void JoinMemcpy(CudaThread thread, MemcpyMeeting meeting) =>
            runtime.JoinMemcpy(thread, meeting, CompleteMeetings);

        public List<string> DescribeWaitsFor(ThreadBlock block)
        {
            var waits = new List<string>();
            foreach (ref var waiter in CollectionsMarshal.AsSpan(_waiters))
            {
                if (waiter.Block == block)
                {
                    waits.Add($"{waiter.Arrived.Count} thread(s) in {waiter.Call}");
                }
            }

            foreach (ref var meeting in CollectionsMarshal.AsSpan(_meetings))
            {
                var count = meeting.Arrived.Count(t => t.Block == block);
                if (count > 0)
                {
                    waits.Add($"{count} thread(s) in {meeting.Call}");
                }
            }

            return waits;
        }

        private void CompleteWaiters() =>
            runtime.CompleteArrivalList(_waiters, MinLiveArrival());

        private long MinLiveArrival()
        {
            var min = long.MaxValue;
            foreach (var block in blocks)
            {
                var blockMin = block.MinLiveClusterArrival();
                if (blockMin < min)
                {
                    min = blockMin;
                }
            }

            return min;
        }
    }

    internal sealed class ArrivalWaitMeeting(string call, long targetRound, ThreadBlock block) : Meeting(call)
    {
        public long TargetRound { get; } = targetRound;

        public ThreadBlock Block { get; } = block;
    }

    internal sealed class CoalescedMeeting(string file, int line) : Meeting("coalesced_threads")
    {
        public string File { get; } = file;

        public int Line { get; } = line;

        public uint Lanes { get; set; }

        public uint ResultMask { get; set; }
    }

    internal class SubGroupMeeting(string call, GroupKey key, int memberCount) : Meeting(call)
    {
        public GroupKey Key { get; } = key;

        public int MemberCount { get; } = memberCount;

        public uint Lanes { get; set; }
    }

    internal sealed class SubGroupExchange<T>(string call, GroupKey key, int memberCount)
        : SubGroupMeeting(call, key, memberCount)
    {
        public T[] Values { get; } = new T[memberCount];

        public bool[] Present { get; } = new bool[memberCount];

        public void Record(int rank, T value)
        {
            Values[rank] = value;
            Present[rank] = true;
        }
    }

    internal sealed class MemcpyMeeting(string call, GroupKey key, int memberCount)
        : SubGroupMeeting(call, key, memberCount)
    {
        public HashSet<(nint Dst, nint Src, nuint Bytes)> Seen { get; } = [];
    }
}
