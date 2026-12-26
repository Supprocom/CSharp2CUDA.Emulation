using System.Collections.Concurrent;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Manages per-launch output buffering for <c>printf</c>, assertion message capture, per-grid device runtime
/// state (streams, events, tail-launch queue, last error), device-side kernel and graph launches, and parameter buffers.
/// </summary>
internal static unsafe class DeviceRuntime
{
    // UGG override: UGG7001
    // Why: these opaque stream handle values match CUDA's special stream identifiers (0..2 documented; 3..7 assigned by this package for device launch streams).
    public const ulong
        StreamLegacyId = 1,
        StreamPerThreadId = 2,
        StreamTailLaunchId = 3,
        StreamFireAndForgetId = 4,
        StreamGraphTailLaunchId = 5,
        StreamGraphFireAndForgetId = 6,
        StreamGraphFireAndForgetAsSiblingId = 7,
        FirstDynamicHandleId = 8;

    // UGG override: UGG7001
    // Why: these are CUDA Runtime API flag constants and fixed device runtime limits (device-runtime.txt).
    public const uint
        StreamDefaultFlag = 0x00,
        StreamNonBlockingFlag = 0x01,
        EventDefaultFlag = 0x00,
        EventBlockingSyncFlag = 0x01,
        EventDisableTimingFlag = 0x02,
        EventInterprocessFlag = 0x04;

    // UGG override: UGG7001
    // Why: these are fixed compute capability 9.0 device limits, runtime version, and parameter buffer alignment from device-runtime.txt.
    public const int
        FuncCachePreferNone = 0,
        MaxThreadsPerBlock = 1024,
        MaxBlockDimX = 1024,
        MaxBlockDimY = 1024,
        MaxBlockDimZ = 64,
        MaxGridDimX = int.MaxValue,
        MaxGridDimY = 65535,
        MaxGridDimZ = 65535,
        MaxSharedMemoryPerBlock = 49152,
        MaxSharedMemoryPerBlockOptin = 232448,
        SharedMemoryPerMultiprocessor = 233472,
        MaxBlocksPerMultiprocessor = 32,
        MaxThreadsPerMultiprocessor = 2048,
        WarpSize = 32,
        MultiProcessorCount = 1,
        ComputeCapabilityMajor = 9,
        ComputeCapabilityMinor = 0,
        CooperativeLaunch = 1,
        PrintfFifoSize = 1048576,
        PendingLaunchLimit = 2048,
        RuntimeVersion = 13050,
        ParameterBufferAlignment = 64,
        WarpRoundGranularity = 32;

    // UGG override: UGG7001
    // Why: CUDA's device heap aligns every allocation to at least 16 bytes, matching DeviceHeap.MinimumAlignment.
    public const nuint HeapMinimumAlignment = 16;

    // UGG override: UGG7001
    // Why: these are CUDA Runtime API cudaDeviceAttr and cudaLimit numeric identifiers from device-runtime.txt.
    private const int
        AttrMaxThreadsPerBlock = 1,
        AttrMaxBlockDimX = 2,
        AttrMaxBlockDimY = 3,
        AttrMaxBlockDimZ = 4,
        AttrMaxGridDimX = 5,
        AttrMaxGridDimY = 6,
        AttrMaxGridDimZ = 7,
        AttrMaxSharedMemoryPerBlock = 8,
        AttrWarpSize = 10,
        AttrMultiProcessorCount = 16,
        AttrComputeCapabilityMajor = 75,
        AttrComputeCapabilityMinor = 76,
        AttrCooperativeLaunch = 95,
        AttrMaxSharedMemoryPerBlockOptin = 97,
        LimitPrintfFifoSize = 1,
        LimitMallocHeapSize = 2,
        LimitDevRuntimePendingLaunchCount = 4;

    private static readonly AsyncLocal<GridRuntimeState?> CurrentGrid = new();
    private static readonly ConcurrentDictionary<nuint, byte> ParameterBuffers = new();
    private static readonly Lock DirectOutputGate = new();
    private static readonly Lock ErrorOutputGate = new();

    [ThreadStatic]
    private static int _hostLastError;

    private static long _nextHandleId = (long)FirstDynamicHandleId - 1;

    public static cudaStream_t StreamLegacy => new(StreamLegacyId);

    public static cudaStream_t StreamPerThread => new(StreamPerThreadId);

    public static cudaStream_t StreamTailLaunch => new(StreamTailLaunchId);

    public static cudaStream_t StreamFireAndForget => new(StreamFireAndForgetId);

    public static cudaStream_t StreamGraphTailLaunch => new(StreamGraphTailLaunchId);

    public static cudaStream_t StreamGraphFireAndForget => new(StreamGraphFireAndForgetId);

    public static cudaStream_t StreamGraphFireAndForgetAsSibling => new(StreamGraphFireAndForgetAsSiblingId);

    public static void Launch(dim3 grid, dim3 block, int sharedBytes, Action kernel) =>
        Launch(grid, block, sharedBytes, default, kernel);

    public static void Launch(dim3 grid, dim3 block, int sharedBytes, cudaStream_t stream, Action kernel)
    {
        if (CudaThread.Running is not null)
        {
            _ = LaunchFromDevice(grid, block, sharedBytes, stream, kernel, parameterBuffer: 0, ownsParameterBuffer: false);
            return;
        }

        LaunchFromHost(grid, block, sharedBytes, kernel);
    }

    public static int LaunchDevice(
        Action<nint>? kernel,
        void* parameterBuffer,
        dim3 gridDimension,
        dim3 blockDimension,
        uint sharedMemSize,
        cudaStream_t stream)
    {
        if (kernel is null)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidDeviceFunction);
        }

        if (sharedMemSize > int.MaxValue)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidConfiguration);
        }

        var bufferAddress = (nuint)parameterBuffer;
        var ownsBuffer = bufferAddress != 0 && ParameterBuffers.ContainsKey(bufferAddress);
        Action action = () => kernel((nint)bufferAddress);

        if (CudaThread.Running is not null)
        {
            return LaunchFromDevice(gridDimension, blockDimension, (int)sharedMemSize, stream, action, bufferAddress, ownsBuffer);
        }

        try
        {
            LaunchFromHost(gridDimension, blockDimension, (int)sharedMemSize, action);
            return (int)cudaError_t.cudaSuccess;
        }
        finally
        {
            if (ownsBuffer)
            {
                FreeParameterBufferIfOwned(bufferAddress);
            }
        }
    }

    public static void* AllocateParameterBuffer(nuint size)
    {
        var address = DeviceHeap.Allocate(size, ParameterBufferAlignment);
        if (address != 0)
        {
            ParameterBuffers[address] = 0;
        }

        return (void*)address;
    }

    public static void WritePrintf(string text)
    {
        if (CurrentGrid.Value is { } grid)
        {
            grid.Output.Append(text);
            return;
        }

        lock (DirectOutputGate)
        {
            Console.Out.Write(text);
        }
    }

    public static string RecordAssertFailure(string message)
    {
        lock (ErrorOutputGate)
        {
            Console.Error.WriteLine(message);
            return CurrentGrid.Value is { } grid ? grid.RecordFirstAssertMessage(message) : message;
        }
    }

    public static int RecordError(int error)
    {
        if (error == (int)cudaError_t.cudaSuccess)
        {
            return error;
        }

        if (CudaThread.Running is { } thread && CurrentGrid.Value is { } grid)
        {
            grid.SetLastError(thread, error);
            return error;
        }

        _hostLastError = error;
        return error;
    }

    public static int GetLastError()
    {
        if (CudaThread.Running is { } thread && CurrentGrid.Value is { } grid)
        {
            return grid.TakeLastError(thread);
        }

        var error = _hostLastError;
        _hostLastError = 0;
        return error;
    }

    public static int PeekAtLastError()
    {
        if (CudaThread.Running is { } thread && CurrentGrid.Value is { } grid)
        {
            return grid.PeekLastError(thread);
        }

        return _hostLastError;
    }

    public static string GetErrorString(int error) => error switch
    {
        (int)cudaError_t.cudaSuccess => "no error",
        (int)cudaError_t.cudaErrorInvalidValue => nameof(cudaError_t.cudaErrorInvalidValue),
        (int)cudaError_t.cudaErrorMemoryAllocation => nameof(cudaError_t.cudaErrorMemoryAllocation),
        (int)cudaError_t.cudaErrorInvalidConfiguration => nameof(cudaError_t.cudaErrorInvalidConfiguration),
        (int)cudaError_t.cudaErrorInvalidPitchValue => nameof(cudaError_t.cudaErrorInvalidPitchValue),
        (int)cudaError_t.cudaErrorInvalidMemcpyDirection => nameof(cudaError_t.cudaErrorInvalidMemcpyDirection),
        (int)cudaError_t.cudaErrorInvalidDeviceFunction => nameof(cudaError_t.cudaErrorInvalidDeviceFunction),
        (int)cudaError_t.cudaErrorInvalidDevice => nameof(cudaError_t.cudaErrorInvalidDevice),
        (int)cudaError_t.cudaErrorUnsupportedLimit => nameof(cudaError_t.cudaErrorUnsupportedLimit),
        (int)cudaError_t.cudaErrorInvalidResourceHandle => nameof(cudaError_t.cudaErrorInvalidResourceHandle),
        (int)cudaError_t.cudaErrorNotReady => nameof(cudaError_t.cudaErrorNotReady),
        (int)cudaError_t.cudaErrorLaunchOutOfResources => nameof(cudaError_t.cudaErrorLaunchOutOfResources),
        (int)cudaError_t.cudaErrorNotSupported => nameof(cudaError_t.cudaErrorNotSupported),
        (int)cudaError_t.cudaErrorUnknown => nameof(cudaError_t.cudaErrorUnknown),
        _ => "unrecognized error code",
    };

    public static bool TryGetDeviceAttribute(int attr, out int value)
    {
        value = attr switch
        {
            AttrMaxThreadsPerBlock => MaxThreadsPerBlock,
            AttrMaxBlockDimX => MaxBlockDimX,
            AttrMaxBlockDimY => MaxBlockDimY,
            AttrMaxBlockDimZ => MaxBlockDimZ,
            AttrMaxGridDimX => MaxGridDimX,
            AttrMaxGridDimY => MaxGridDimY,
            AttrMaxGridDimZ => MaxGridDimZ,
            AttrMaxSharedMemoryPerBlock => MaxSharedMemoryPerBlock,
            AttrWarpSize => WarpSize,
            AttrMultiProcessorCount => MultiProcessorCount,
            AttrComputeCapabilityMajor => ComputeCapabilityMajor,
            AttrComputeCapabilityMinor => ComputeCapabilityMinor,
            AttrCooperativeLaunch => CooperativeLaunch,
            AttrMaxSharedMemoryPerBlockOptin => MaxSharedMemoryPerBlockOptin,
            _ => 0,
        };
        return attr is AttrMaxThreadsPerBlock or AttrMaxBlockDimX or AttrMaxBlockDimY or AttrMaxBlockDimZ
            or AttrMaxGridDimX or AttrMaxGridDimY or AttrMaxGridDimZ or AttrMaxSharedMemoryPerBlock
            or AttrWarpSize or AttrMultiProcessorCount or AttrComputeCapabilityMajor or AttrComputeCapabilityMinor
            or AttrCooperativeLaunch or AttrMaxSharedMemoryPerBlockOptin;
    }

    public static bool TryGetDeviceLimit(int limit, out nuint value)
    {
        value = limit switch
        {
            LimitPrintfFifoSize => PrintfFifoSize,
            LimitMallocHeapSize => (nuint)DeviceHeap.LimitBytes,
            LimitDevRuntimePendingLaunchCount => PendingLaunchLimit,
            _ => 0,
        };
        return limit is LimitPrintfFifoSize or LimitMallocHeapSize or LimitDevRuntimePendingLaunchCount;
    }

    public static int CreateStream(out cudaStream_t stream, uint flags)
    {
        stream = default;
        if (flags != StreamNonBlockingFlag)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var id = unchecked((ulong)Interlocked.Increment(ref _nextHandleId));
        var created = new cudaStream_t(id);
        GetOrCreateGrid().AddStream(created);
        stream = created;
        return (int)cudaError_t.cudaSuccess;
    }

    public static int DestroyStream(cudaStream_t stream) =>
        GetOrCreateGrid().RemoveStream(stream)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);

    public static int StreamWaitEvent(cudaStream_t stream, cudaEvent_t eventHandle, uint flags)
    {
        if (flags != 0)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var grid = GetOrCreateGrid();
        return IsValidRuntimeStream(grid, stream) && grid.ContainsEvent(eventHandle)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
    }

    public static int CreateEvent(out cudaEvent_t eventHandle, uint flags)
    {
        eventHandle = default;
        var allowedMask = EventBlockingSyncFlag | EventDisableTimingFlag;
        if ((flags & EventDisableTimingFlag) == 0 || (flags & ~allowedMask) != 0)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var id = unchecked((ulong)Interlocked.Increment(ref _nextHandleId));
        var created = new cudaEvent_t(id);
        GetOrCreateGrid().AddEvent(created);
        eventHandle = created;
        return (int)cudaError_t.cudaSuccess;
    }

    public static int RecordEvent(cudaEvent_t eventHandle, cudaStream_t stream)
    {
        var grid = GetOrCreateGrid();
        return grid.ContainsEvent(eventHandle) && IsValidRuntimeStream(grid, stream)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
    }

    public static int DestroyEvent(cudaEvent_t eventHandle) =>
        GetOrCreateGrid().RemoveEvent(eventHandle)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);

    public static bool IsValidRuntimeStream(cudaStream_t stream) =>
        IsValidRuntimeStream(GetOrCreateGrid(), stream);

    public static bool IsGraphLaunchStream(cudaStream_t stream) =>
        stream == StreamGraphTailLaunch
        || stream == StreamGraphFireAndForget
        || stream == StreamGraphFireAndForgetAsSibling;

    public static int LaunchGraph(cudaGraphExec_t? graphExec, cudaStream_t stream)
    {
        if (graphExec is null)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        if (!IsGraphLaunchStream(stream))
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (!graphExec.TryAcquire())
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var grid = GetOrCreateGrid();
        if (!grid.TryEnqueueTail(graphExec.Execute))
        {
            graphExec.Release();
            return RecordError((int)cudaError_t.cudaErrorLaunchOutOfResources);
        }

        return (int)cudaError_t.cudaSuccess;
    }

    public static bool IsSharedPointer(nint address)
    {
        CaptureCurrentBlock();
        var current = CurrentGrid.Value;
        while (current is not null)
        {
            if (current.Block is { } block && block.Shared.Contains(address))
            {
                return true;
            }

            current = current.Parent;
        }

        return false;
    }

    public static bool IsSupportedDeviceCopyKind(cudaMemcpyKind kind) =>
        kind is cudaMemcpyKind.cudaMemcpyDeviceToDevice or cudaMemcpyKind.cudaMemcpyDefault;

    public static int ComputeActiveBlocksPerMultiprocessor(int blockSize, nuint dynamicSMemSize)
    {
        if (blockSize > MaxThreadsPerBlock || dynamicSMemSize > MaxSharedMemoryPerBlockOptin)
        {
            return 0;
        }

        var active = Math.Min(MaxBlocksPerMultiprocessor, MaxThreadsPerMultiprocessor / blockSize);
        if (dynamicSMemSize > 0)
        {
            var byShared = SharedMemoryPerMultiprocessor / dynamicSMemSize;
            active = (int)Math.Min((nuint)active, byShared);
        }

        return active;
    }

    public static int ComputePotentialBlockSize(int blockSizeLimit)
    {
        var size = blockSizeLimit == 0 ? MaxThreadsPerBlock : Math.Min(blockSizeLimit, MaxThreadsPerBlock);
        if (size >= WarpRoundGranularity)
        {
            size -= size % WarpRoundGranularity;
        }

        return size;
    }

    private static void LaunchFromHost(dim3 grid, dim3 block, int sharedBytes, Action kernel)
    {
        var previous = CurrentGrid.Value;
        var state = previous is null
            ? GridRuntimeState.CreateRoot(Console.Out)
            : previous.CreateChild();
        var isRoot = previous is null;
        CurrentGrid.Value = state;
        try
        {
            ThreadBlock.Run(grid, block, sharedBytes, kernel);
            state.DrainTailQueue();
        }
        finally
        {
            CurrentGrid.Value = previous;
            if (isRoot)
            {
                state.Output.Flush();
            }
        }
    }

    private static int LaunchFromDevice(
        dim3 grid,
        dim3 block,
        int sharedBytes,
        cudaStream_t stream,
        Action kernel,
        nuint parameterBuffer,
        bool ownsParameterBuffer)
    {
        var thread = CudaThread.Current;
        var parentGrid = GetOrCreateGrid();
        parentGrid.CaptureBlock(thread.Block);

        if (!IsValidRuntimeStream(parentGrid, stream))
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (grid.x == 0 || grid.y == 0 || grid.z == 0 || block.x == 0 || block.y == 0 || block.z == 0)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        if (block.x > MaxBlockDimX || block.y > MaxBlockDimY || block.z > MaxBlockDimZ
            || (ulong)block.x * block.y * block.z > MaxThreadsPerBlock)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidConfiguration);
        }

        Action childInvocation = () => RunChildGrid(parentGrid, grid, block, sharedBytes, kernel, parameterBuffer, ownsParameterBuffer);
        if (stream == StreamTailLaunch)
        {
            return parentGrid.TryEnqueueTail(childInvocation)
                ? (int)cudaError_t.cudaSuccess
                : RecordError((int)cudaError_t.cudaErrorLaunchOutOfResources);
        }

        childInvocation();
        return (int)cudaError_t.cudaSuccess;
    }

    private static void RunChildGrid(
        GridRuntimeState parentGrid,
        dim3 grid,
        dim3 block,
        int sharedBytes,
        Action kernel,
        nuint parameterBuffer,
        bool ownsParameterBuffer)
    {
        var previous = CurrentGrid.Value;
        var childGrid = parentGrid.CreateChild();
        CurrentGrid.Value = childGrid;
        Interlocked.MemoryBarrier();
        try
        {
            ThreadBlock.Run(grid, block, sharedBytes, kernel);
            childGrid.DrainTailQueue();
        }
        finally
        {
            CurrentGrid.Value = previous;
            if (ownsParameterBuffer)
            {
                FreeParameterBufferIfOwned(parameterBuffer);
            }
        }
    }

    private static void FreeParameterBufferIfOwned(nuint address)
    {
        if (ParameterBuffers.TryRemove(address, out _))
        {
            DeviceHeap.Free(address);
        }
    }

    private static bool IsValidRuntimeStream(GridRuntimeState grid, cudaStream_t stream) =>
        stream == default
        || stream == StreamLegacy
        || stream == StreamPerThread
        || stream == StreamTailLaunch
        || stream == StreamFireAndForget
        || grid.ContainsStream(stream);

    private static void CaptureCurrentBlock()
    {
        if (CudaThread.Running is { } thread && CurrentGrid.Value is { } grid)
        {
            grid.CaptureBlock(thread.Block);
        }
    }

    private static GridRuntimeState GetOrCreateGrid()
    {
        if (CurrentGrid.Value is { } existing)
        {
            return existing;
        }

        var created = GridRuntimeState.CreateRoot(Console.Out);
        CurrentGrid.Value = created;
        return created;
    }

    private sealed class OutputBuffer(TextWriter writer)
    {
        private readonly Lock _gate = new();
        private readonly List<string> _lines = [];

        public void Append(string text)
        {
            lock (_gate)
            {
                _lines.Add(text);
            }
        }

        public void Flush()
        {
            string[] snapshot;
            lock (_gate)
            {
                snapshot = [.. _lines];
                _lines.Clear();
            }

            foreach (var line in snapshot)
            {
                writer.Write(line);
            }
        }
    }

    private sealed class GridRuntimeState
    {
        private readonly Lock _gate = new();
        private readonly HashSet<cudaStream_t> _streams = [];
        private readonly HashSet<cudaEvent_t> _events = [];
        private readonly Queue<Action> _tailQueue = [];
        private readonly ConcurrentDictionary<(uint Bx, uint By, uint Bz, uint Tx, uint Ty, uint Tz), int> _lastErrors = new();
        private readonly GridRuntimeState _root;
        private ThreadBlock? _block;
        private string? _firstAssertMessage;

        private GridRuntimeState(GridRuntimeState? parent, OutputBuffer output)
        {
            Parent = parent;
            Output = output;
            _root = parent?._root ?? this;
        }

        public GridRuntimeState? Parent { get; }

        public OutputBuffer Output { get; }

        public ThreadBlock? Block => Volatile.Read(ref _block);

        public static GridRuntimeState CreateRoot(TextWriter writer) => new(parent: null, new OutputBuffer(writer));

        public GridRuntimeState CreateChild() => new(this, Output);

        public void CaptureBlock(ThreadBlock block) => Volatile.Write(ref _block, block);

        public string RecordFirstAssertMessage(string message) =>
            Interlocked.CompareExchange(ref _root._firstAssertMessage, message, null) ?? message;

        public void AddStream(cudaStream_t stream)
        {
            lock (_gate)
            {
                _streams.Add(stream);
            }
        }

        public bool ContainsStream(cudaStream_t stream)
        {
            lock (_gate)
            {
                return _streams.Contains(stream);
            }
        }

        public bool RemoveStream(cudaStream_t stream)
        {
            lock (_gate)
            {
                return _streams.Remove(stream);
            }
        }

        public void AddEvent(cudaEvent_t eventHandle)
        {
            lock (_gate)
            {
                _events.Add(eventHandle);
            }
        }

        public bool ContainsEvent(cudaEvent_t eventHandle)
        {
            lock (_gate)
            {
                return _events.Contains(eventHandle);
            }
        }

        public bool RemoveEvent(cudaEvent_t eventHandle)
        {
            lock (_gate)
            {
                return _events.Remove(eventHandle);
            }
        }

        public bool TryEnqueueTail(Action action)
        {
            lock (_gate)
            {
                if (_tailQueue.Count >= PendingLaunchLimit)
                {
                    return false;
                }

                _tailQueue.Enqueue(action);
                return true;
            }
        }

        public void DrainTailQueue()
        {
            while (TryDequeueTail(out var action))
            {
                action();
            }
        }

        public void SetLastError(CudaThread thread, int error) => _lastErrors[ThreadKey(thread)] = error;

        public int PeekLastError(CudaThread thread) => _lastErrors.GetValueOrDefault(ThreadKey(thread));

        public int TakeLastError(CudaThread thread) =>
            _lastErrors.TryRemove(ThreadKey(thread), out var error) ? error : 0;

        private static (uint Bx, uint By, uint Bz, uint Tx, uint Ty, uint Tz) ThreadKey(CudaThread thread) =>
            (thread.Block.BlockIdx.x, thread.Block.BlockIdx.y, thread.Block.BlockIdx.z,
                thread.ThreadIdx.x, thread.ThreadIdx.y, thread.ThreadIdx.z);

        private bool TryDequeueTail(out Action action)
        {
            lock (_gate)
            {
                if (_tailQueue.Count == 0)
                {
                    action = null!;
                    return false;
                }

                action = _tailQueue.Dequeue();
                return true;
            }
        }
    }
}
