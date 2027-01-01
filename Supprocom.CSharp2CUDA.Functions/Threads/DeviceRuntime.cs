using System.Collections.Concurrent;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Manages per-launch output buffering for <c>printf</c>, assertion message capture, per-grid device runtime
/// state (streams, events, tail-launch queue, last error), device-side kernel and graph launches, and parameter buffers.
/// </summary>
internal static unsafe class DeviceRuntime
{
    public const ulong
        StreamLegacyId = 1,
        StreamPerThreadId = 2,
        StreamTailLaunchId = 3,
        StreamFireAndForgetId = 4,
        StreamGraphTailLaunchId = 5,
        StreamGraphFireAndForgetId = 6,
        StreamGraphFireAndForgetAsSiblingId = 7,
        FirstDynamicHandleId = 8;

    public const uint
        StreamDefaultFlag = 0x00,
        StreamNonBlockingFlag = 0x01,
        EventDefaultFlag = 0x00,
        EventBlockingSyncFlag = 0x01,
        EventDisableTimingFlag = 0x02,
        EventInterprocessFlag = 0x04;

    // UGG override: UGG7001
    // Why: these are fixed compute capability 9.0 device limits, runtime version, and parameter buffer alignment from the CUDA Runtime API and the CUDA C++ Programming Guide, "Compute Capabilities".
    public const int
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
    // Why: the CUDA C++ Programming Guide says memory from the runtime API's allocation routines is always aligned to at least 256 bytes.
    private const nuint HostAllocationAlignment = 256;

    private static readonly AsyncLocal<GridRuntimeState?> CurrentGrid = new();
    private static readonly ConcurrentDictionary<nuint, byte> ParameterBuffers = new();
    private static readonly ConcurrentDictionary<nuint, byte> HostAllocations = new();
    private static readonly Lock DirectOutputGate = new();
    private static readonly Lock ErrorOutputGate = new();

    // The streams and events made outside a launch. It is never a launch's state, so CurrentGrid never holds it.
    private static readonly GridRuntimeState Host = GridRuntimeState.CreateRoot(TextWriter.Null);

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
        var address = DeviceHeap.Shared.Allocate(size, ParameterBufferAlignment);
        if (address != 0)
        {
            ParameterBuffers[address] = 0;
        }

        return (void*)address;
    }

    // cudaMalloc's memory, which is no part of the heap of the kernels' malloc.
    public static void* AllocateHostMemory(nuint size)
    {
        void* pointer;
        try
        {
            pointer = NativeMemory.AlignedAlloc(size, HostAllocationAlignment);
        }
        catch (OutOfMemoryException)
        {
            return null;
        }

        HostAllocations[(nuint)pointer] = 0;
        return pointer;
    }

    public static bool TryFreeHostMemory(nuint address)
    {
        if (!HostAllocations.TryRemove(address, out _))
        {
            return false;
        }

        NativeMemory.AlignedFree((void*)address);
        return true;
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

    private static readonly Dictionary<int, string> ErrorStrings = new()
    {
        [(int)cudaError_t.cudaSuccess] = "no error",
        [(int)cudaError_t.cudaErrorInvalidValue] = nameof(cudaError_t.cudaErrorInvalidValue),
        [(int)cudaError_t.cudaErrorMemoryAllocation] = nameof(cudaError_t.cudaErrorMemoryAllocation),
        [(int)cudaError_t.cudaErrorInvalidConfiguration] = nameof(cudaError_t.cudaErrorInvalidConfiguration),
        [(int)cudaError_t.cudaErrorInvalidPitchValue] = nameof(cudaError_t.cudaErrorInvalidPitchValue),
        [(int)cudaError_t.cudaErrorInvalidMemcpyDirection] = nameof(cudaError_t.cudaErrorInvalidMemcpyDirection),
        [(int)cudaError_t.cudaErrorInvalidDeviceFunction] = nameof(cudaError_t.cudaErrorInvalidDeviceFunction),
        [(int)cudaError_t.cudaErrorInvalidDevice] = nameof(cudaError_t.cudaErrorInvalidDevice),
        [(int)cudaError_t.cudaErrorUnsupportedLimit] = nameof(cudaError_t.cudaErrorUnsupportedLimit),
        [(int)cudaError_t.cudaErrorInvalidResourceHandle] = nameof(cudaError_t.cudaErrorInvalidResourceHandle),
        [(int)cudaError_t.cudaErrorNotReady] = nameof(cudaError_t.cudaErrorNotReady),
        [(int)cudaError_t.cudaErrorLaunchOutOfResources] = nameof(cudaError_t.cudaErrorLaunchOutOfResources),
        [(int)cudaError_t.cudaErrorNotSupported] = nameof(cudaError_t.cudaErrorNotSupported),
        [(int)cudaError_t.cudaErrorUnknown] = nameof(cudaError_t.cudaErrorUnknown),
    };

    public static string GetErrorString(int error)
    {
        // UGG override: UGG3103
        // Why: CUDA Runtime API specifies that cudaGetErrorString returns "unrecognized error code" for unknown codes.
        return ErrorStrings.TryGetValue(error, out var text) ? text : "unrecognized error code";
    }

    public static int GetDeviceAttribute(out int value, cudaDeviceAttr attr, int device)
    {
        if (device != 0)
        {
            value = 0;
            return RecordError((int)cudaError_t.cudaErrorInvalidDevice);
        }

        switch (attr)
        {
            case cudaDeviceAttr.cudaDevAttrMaxThreadsPerBlock:
                value = MaxThreadsPerBlock;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxBlockDimX:
                value = MaxBlockDimX;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxBlockDimY:
                value = MaxBlockDimY;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxBlockDimZ:
                value = MaxBlockDimZ;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxGridDimX:
                value = MaxGridDimX;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxGridDimY:
                value = MaxGridDimY;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxGridDimZ:
                value = MaxGridDimZ;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxSharedMemoryPerBlock:
                value = MaxSharedMemoryPerBlock;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrWarpSize:
                value = WarpSize;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMultiProcessorCount:
                value = MultiProcessorCount;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrComputeCapabilityMajor:
                value = ComputeCapabilityMajor;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrComputeCapabilityMinor:
                value = ComputeCapabilityMinor;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrCooperativeLaunch:
                value = CooperativeLaunch;
                return (int)cudaError_t.cudaSuccess;
            case cudaDeviceAttr.cudaDevAttrMaxSharedMemoryPerBlockOptin:
                value = MaxSharedMemoryPerBlockOptin;
                return (int)cudaError_t.cudaSuccess;
            default:
                value = 0;
                return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }
    }

    public static int GetDeviceLimit(out nuint value, cudaLimit limit)
    {
        switch (limit)
        {
            case cudaLimit.cudaLimitPrintfFifoSize:
                value = PrintfFifoSize;
                return (int)cudaError_t.cudaSuccess;
            case cudaLimit.cudaLimitMallocHeapSize:
                value = (nuint)DeviceHeap.Shared.LimitBytes;
                return (int)cudaError_t.cudaSuccess;
            case cudaLimit.cudaLimitDevRuntimePendingLaunchCount:
                value = PendingLaunchLimit;
                return (int)cudaError_t.cudaSuccess;
            default:
                value = 0;
                return RecordError((int)cudaError_t.cudaErrorUnsupportedLimit);
        }
    }

    public static int SetDeviceLimit(cudaLimit limit, nuint value)
    {
        if (limit != cudaLimit.cudaLimitMallocHeapSize)
        {
            return RecordError((int)cudaError_t.cudaErrorUnsupportedLimit);
        }

        if ((ulong)value > (ulong)long.MaxValue)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        return DeviceHeap.Shared.TrySetLimit((long)value)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidValue);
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
        CurrentOrHostGrid().AddStream(created);
        stream = created;
        return (int)cudaError_t.cudaSuccess;
    }

    public static int DestroyStream(cudaStream_t stream) =>
        CurrentOrHostGrid().RemoveStream(stream)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);

    public static int StreamWaitEvent(cudaStream_t stream, cudaEvent_t eventHandle, uint flags)
    {
        if (flags != 0)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var grid = CurrentOrHostGrid();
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
        CurrentOrHostGrid().AddEvent(created);
        eventHandle = created;
        return (int)cudaError_t.cudaSuccess;
    }

    public static int RecordEvent(cudaEvent_t eventHandle, cudaStream_t stream)
    {
        var grid = CurrentOrHostGrid();
        return grid.ContainsEvent(eventHandle) && IsValidRuntimeStream(grid, stream)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
    }

    public static int DestroyEvent(cudaEvent_t eventHandle) =>
        CurrentOrHostGrid().RemoveEvent(eventHandle)
            ? (int)cudaError_t.cudaSuccess
            : RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);

    public static bool IsValidRuntimeStream(cudaStream_t stream) =>
        IsValidRuntimeStream(CurrentOrHostGrid(), stream);

    public static bool IsGraphLaunchStream(cudaStream_t stream) =>
        stream.Handle is StreamGraphTailLaunchId
            or StreamGraphFireAndForgetId
            or StreamGraphFireAndForgetAsSiblingId;

    public static int LaunchGraph(cudaGraphExec_t? graphExec, cudaStream_t stream)
    {
        if (graphExec is null)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        // The graph streams belong to a running kernel; outside one, nothing would ever run the graph.
        if (!IsGraphLaunchStream(stream) || CurrentGrid.Value is not { } grid)
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (!graphExec.TryAcquire())
        {
            return RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        if (!grid.TryEnqueueTail(graphExec.Execute, graphExec.Release))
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
            if (current.Block is { } block
                && Array.Exists(block.ClusterBlocks, member => member.Shared.Contains(address)))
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

    // Runs one launch with a state of its own, which shares the output of the launch it was made in.
    public static void RunGrid(Action run)
    {
        // A kernel that launches keeps its block's shared memory known to the new launch.
        CaptureCurrentBlock();
        var previous = CurrentGrid.Value;
        var state = previous?.CreateChild() ?? GridRuntimeState.CreateRoot(Console.Out);
        CurrentGrid.Value = state;
        try
        {
            run();
            state.DrainTailQueue();
        }
        finally
        {
            // Empty unless the kernel or a queued launch threw.
            state.DropTailQueue();
            CurrentGrid.Value = previous;
            if (previous is null)
            {
                state.Output.Flush();
            }
        }
    }

    private static void LaunchFromHost(dim3 grid, dim3 block, int sharedBytes, Action kernel) =>
        RunGrid(() => ThreadBlock.Run(grid, block, sharedBytes, kernel));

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
        var parentGrid = CurrentOrHostGrid();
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

        // Runs once for every child launch, whether the launch ran or was dropped from the queue.
        Action release = () =>
        {
            if (ownsParameterBuffer)
            {
                FreeParameterBufferIfOwned(parameterBuffer);
            }
        };
        Action childInvocation = () => RunChildGrid(grid, block, sharedBytes, kernel, release);
        if (stream.Handle == StreamTailLaunchId)
        {
            return parentGrid.TryEnqueueTail(childInvocation, release)
                ? (int)cudaError_t.cudaSuccess
                : RecordError((int)cudaError_t.cudaErrorLaunchOutOfResources);
        }

        childInvocation();
        return (int)cudaError_t.cudaSuccess;
    }

    private static void RunChildGrid(
        dim3 grid,
        dim3 block,
        int sharedBytes,
        Action kernel,
        Action release)
    {
        try
        {
            RunGrid(() =>
            {
                Interlocked.MemoryBarrier();
                ThreadBlock.Run(grid, block, sharedBytes, kernel);
            });
        }
        finally
        {
            release();
        }
    }

    private static void FreeParameterBufferIfOwned(nuint address)
    {
        if (ParameterBuffers.TryRemove(address, out _))
        {
            DeviceHeap.Shared.Free(address);
        }
    }

    private static bool IsValidRuntimeStream(GridRuntimeState grid, cudaStream_t stream) =>
        stream.Handle is 0
            or StreamLegacyId
            or StreamPerThreadId
            or StreamTailLaunchId
            or StreamFireAndForgetId
        || grid.ContainsStream(stream);

    private static void CaptureCurrentBlock()
    {
        if (CudaThread.Running is { } thread && CurrentGrid.Value is { } grid)
        {
            grid.CaptureBlock(thread.Block);
        }
    }

    private static GridRuntimeState CurrentOrHostGrid() => CurrentGrid.Value ?? Host;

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
        private readonly HashSet<ulong> _streams = [];
        private readonly HashSet<ulong> _events = [];
        private readonly Queue<(Action Run, Action Drop)> _tailQueue = [];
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
                _streams.Add(stream.Handle);
            }
        }

        public bool ContainsStream(cudaStream_t stream)
        {
            lock (_gate)
            {
                return _streams.Contains(stream.Handle);
            }
        }

        public bool RemoveStream(cudaStream_t stream)
        {
            lock (_gate)
            {
                return _streams.Remove(stream.Handle);
            }
        }

        public void AddEvent(cudaEvent_t eventHandle)
        {
            lock (_gate)
            {
                _events.Add(eventHandle.Handle);
            }
        }

        public bool ContainsEvent(cudaEvent_t eventHandle)
        {
            lock (_gate)
            {
                return _events.Contains(eventHandle.Handle);
            }
        }

        public bool RemoveEvent(cudaEvent_t eventHandle)
        {
            lock (_gate)
            {
                return _events.Remove(eventHandle.Handle);
            }
        }

        public bool TryEnqueueTail(Action run, Action drop)
        {
            lock (_gate)
            {
                if (_tailQueue.Count >= PendingLaunchLimit)
                {
                    return false;
                }

                _tailQueue.Enqueue((run, drop));
                return true;
            }
        }

        public void DrainTailQueue()
        {
            while (TryDequeueTail(out var launch))
            {
                launch.Run();
            }
        }

        public void DropTailQueue()
        {
            while (TryDequeueTail(out var launch))
            {
                launch.Drop();
            }
        }

        public void SetLastError(CudaThread thread, int error) => _lastErrors[ThreadKey(thread)] = error;

        public int PeekLastError(CudaThread thread) => _lastErrors.GetValueOrDefault(ThreadKey(thread));

        public int TakeLastError(CudaThread thread) =>
            _lastErrors.TryRemove(ThreadKey(thread), out var error) ? error : 0;

        private static (uint Bx, uint By, uint Bz, uint Tx, uint Ty, uint Tz) ThreadKey(CudaThread thread) =>
            (thread.Block.BlockIdx.x, thread.Block.BlockIdx.y, thread.Block.BlockIdx.z,
                thread.ThreadIdx.x, thread.ThreadIdx.y, thread.ThreadIdx.z);

        private bool TryDequeueTail(out (Action Run, Action Drop) launch)
        {
            lock (_gate)
            {
                return _tailQueue.TryDequeue(out launch);
            }
        }
    }
}
