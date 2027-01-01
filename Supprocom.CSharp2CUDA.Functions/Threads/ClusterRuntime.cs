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

    private static readonly ConcurrentDictionary<MethodInfo, bool> NonPortableClusterAllowed = new();

    private readonly Meeting _nextWave = new("the next wave");
    private readonly ClusterGroupState[] _clusterStates;
    private readonly CudaThread[] _allThreads;
    private readonly Action _kernel;
    private readonly List<ArrivalWaitMeeting> _gridWaiters = [];
    private readonly List<SubGroupMeeting> _gridMeetings = [];
    private Exception? _failure;
    private int _live;
    private int _waiting;
    private bool _finished;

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
        _waiting++;
    }

    public static void Wake(CudaThread thread)
    {
        thread.WaitsFor = null;
        thread.Block.ClearWaitingLane(thread);
        thread.Signal();
    }

    public void CompleteWaiting(List<CudaThread> arrived)
    {
        _waiting -= arrived.Count;
        foreach (ref var thread in CollectionsMarshal.AsSpan(arrived))
        {
            Wake(thread);
        }

        Monitor.PulseAll(Gate);
    }

    public void CompleteCoalescedMeetings(ThreadBlock block, int warp)
    {
        var pending = block.CoalescedMeetings(warp);
        if (pending.Count == 0)
        {
            return;
        }

        var live = block.LiveLanes(warp);
        if ((block.WaitingLanes(warp) & live) != live)
        {
            return;
        }

        foreach (ref var meeting in CollectionsMarshal.AsSpan(pending))
        {
            meeting.ResultMask = meeting.Lanes;
            CompleteWaiting(meeting.Arrived);
        }

        pending.Clear();
    }

    public uint MeetCoalesced(CudaThread thread, string file, int line)
    {
        CoalescedMeeting meeting;
        lock (Gate)
        {
            ThrowIfStopped();
            var pending = thread.Block.CoalescedMeetings(thread.Warp);
            var existing = pending.Find(other =>
                other.Line == line && string.Equals(other.File, file, StringComparison.Ordinal));
            if (existing is null)
            {
                existing = new CoalescedMeeting(file, line);
                pending.Add(existing);
            }

            meeting = existing;
            meeting.Lanes |= 1u << thread.Lane;
            Join(thread, meeting);
            CompleteCoalescedMeetings(thread.Block, thread.Warp);
            StopIfDeadlocked();
            thread.WaitLocked();
        }

        ThrowIfStopped();
        return meeting.ResultMask;
    }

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
            if (round > MinLiveGridArrival())
            {
                var meeting = new ArrivalWaitMeeting(call, round, thread.Block);
                _gridWaiters.Add(meeting);
                Join(thread, meeting);
                CompleteCoalescedMeetings(thread.Block, thread.Warp);
                StopIfDeadlocked();
                thread.WaitLocked();
                ThrowIfStopped();
            }
        }
    }

    public void CompleteGridMeetings()
    {
        CompleteGridWaiters();
        for (var i = _gridMeetings.Count - 1; i >= 0; i--)
        {
            var meeting = _gridMeetings[i];
            if (meeting.Arrived.Count == _live)
            {
                _gridMeetings.RemoveAt(i);
                CompleteWaiting(meeting.Arrived);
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

        SubGroupExchange<T> exchange;
        lock (Gate)
        {
            ThrowIfStopped();
            exchange = GetOrCreateExchange<T>(_gridMeetings, call, key, memberCount);
            if (recordValue)
            {
                exchange.Record(rank, value);
            }

            Join(thread, exchange);
            CompleteGridMeetings();
            CompleteCoalescedMeetings(thread.Block, thread.Warp);
            StopIfDeadlocked();
            thread.WaitLocked();
        }

        ThrowIfStopped();
        return exchange;
    }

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

    public void JoinGridMemcpy(CudaThread thread, MemcpyMeeting meeting)
    {
        lock (Gate)
        {
            ThrowIfStopped();
            Join(thread, meeting);
            CompleteGridMeetings();
            CompleteCoalescedMeetings(thread.Block, thread.Warp);
            StopIfDeadlocked();
            thread.WaitLocked();
        }

        ThrowIfStopped();
    }

    public void CompleteArrivalList(List<ArrivalWaitMeeting> waiters, long minArrival)
    {
        for (var i = waiters.Count - 1; i >= 0; i--)
        {
            var waiter = waiters[i];
            if (waiter.TargetRound <= minArrival)
            {
                waiters.RemoveAt(i);
                CompleteWaiting(waiter.Arrived);
            }
        }
    }

    public void StopIfDeadlocked()
    {
        if (_live <= 0 || _waiting != _live || _failure is not null)
        {
            return;
        }

        // UGG override: UGG7001
        // Why: a single-block deadlock formats a simpler diagnostic message than a multi-block deadlock.
        if (Blocks is [var single])
        {
            Stop(BuildSingleBlockDeadlock(single));
            return;
        }

        Stop(BuildMultiBlockDeadlock());
    }

    private InvalidOperationException BuildSingleBlockDeadlock(ThreadBlock single)
    {
        var waits = CollectBlockWaits(single);
        return new InvalidOperationException(
            $"Deadlock in block ({single.BlockIdx.x}, {single.BlockIdx.y}, {single.BlockIdx.z}): " +
            $"every thread that hasn't finished waits, and no call can complete: {string.Join("; ", waits)}.");
    }

    private InvalidOperationException BuildMultiBlockDeadlock()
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

            Monitor.PulseAll(Gate);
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
            thread.WaitLocked();
            return _failure is null && !_finished;
        }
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
                var allocaMark = DeviceHeap.PushAllocaFrame();
                try
                {
                    _kernel();
                }
                finally
                {
                    DeviceHeap.PopAllocaFrame(allocaMark);
                }

                if (!Exit(thread))
                {
                    return;
                }
            }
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
                var allocaMark = DeviceHeap.PushAllocaFrame();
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
                    DeviceHeap.PopAllocaFrame(allocaMark);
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
            _waiting = 0;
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
        Monitor.PulseAll(Gate);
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
                if (round > MinLiveArrival())
                {
                    var meeting = new ArrivalWaitMeeting(call, round, thread.Block);
                    _waiters.Add(meeting);
                    runtime.Join(thread, meeting);
                    runtime.CompleteCoalescedMeetings(thread.Block, thread.Warp);
                    runtime.StopIfDeadlocked();
                    thread.WaitLocked();
                    runtime.ThrowIfStopped();
                }
            }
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
                    runtime.CompleteWaiting(meeting.Arrived);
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
            bool recordValue = true)
        {
            SubGroupExchange<T> exchange;
            lock (runtime.Gate)
            {
                runtime.ThrowIfStopped();
                exchange = GetOrCreateExchange<T>(_meetings, call, key, memberCount);
                if (recordValue)
                {
                    exchange.Record(rank, value);
                }

                runtime.Join(thread, exchange);
                CompleteMeetings();
                runtime.CompleteCoalescedMeetings(thread.Block, thread.Warp);
                runtime.StopIfDeadlocked();
                thread.WaitLocked();
            }

            runtime.ThrowIfStopped();
            return exchange;
        }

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

        public void JoinMemcpy(CudaThread thread, MemcpyMeeting meeting)
        {
            lock (runtime.Gate)
            {
                runtime.ThrowIfStopped();
                runtime.Join(thread, meeting);
                CompleteMeetings();
                runtime.CompleteCoalescedMeetings(thread.Block, thread.Warp);
                runtime.StopIfDeadlocked();
                thread.WaitLocked();
            }

            runtime.ThrowIfStopped();
        }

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
