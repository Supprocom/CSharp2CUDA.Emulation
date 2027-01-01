using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Default stream creation flag.</summary>
    /// <remarks>
    /// <para>Result: exact CUDA constant value <c>0x00</c>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaStreamDefault")]
    public const uint cudaStreamDefault = DeviceRuntime.StreamDefaultFlag;

    /// <summary>Stream creation flag disabling implicit synchronization with the legacy default stream.</summary>
    /// <remarks>
    /// <para>Result: exact CUDA constant value <c>0x01</c>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaStreamNonBlocking")]
    public const uint cudaStreamNonBlocking = DeviceRuntime.StreamNonBlockingFlag;

    /// <summary>Default event creation flag.</summary>
    /// <remarks>
    /// <para>Result: exact CUDA constant value <c>0x00</c>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaEventDefault")]
    public const uint cudaEventDefault = DeviceRuntime.EventDefaultFlag;

    /// <summary>Event creation flag requesting blocking synchronization.</summary>
    /// <remarks>
    /// <para>Result: exact CUDA constant value <c>0x01</c>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaEventBlockingSync")]
    public const uint cudaEventBlockingSync = DeviceRuntime.EventBlockingSyncFlag;

    /// <summary>Event creation flag disabling timing data; required for device-side event creation.</summary>
    /// <remarks>
    /// <para>Result: exact CUDA constant value <c>0x02</c>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime"; CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaEventDisableTiming")]
    public const uint cudaEventDisableTiming = DeviceRuntime.EventDisableTimingFlag;

    /// <summary>Event creation flag enabling interprocess sharing.</summary>
    /// <remarks>
    /// <para>Result: exact CUDA constant value <c>0x04</c>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaEventInterprocess")]
    public const uint cudaEventInterprocess = DeviceRuntime.EventInterprocessFlag;

    /// <summary>Handle representing the legacy default stream.</summary>
    /// <remarks>
    /// <para>Result: exact opaque stream handle.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaStreamLegacy")]
    public static cudaStream_t cudaStreamLegacy => DeviceRuntime.StreamLegacy;

    /// <summary>Handle representing the per-thread default stream.</summary>
    /// <remarks>
    /// <para>Result: exact opaque stream handle.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime".</para>
    /// </remarks>
    [CudaName("cudaStreamPerThread")]
    public static cudaStream_t cudaStreamPerThread => DeviceRuntime.StreamPerThread;

    /// <summary>Special device stream that queues child launches to run after all parent blocks and non-tail children finish.</summary>
    /// <remarks>
    /// <para>Result: opaque handle representing CUDA's <c>cudaStreamTailLaunch</c>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaStreamTailLaunch")]
    public static cudaStream_t cudaStreamTailLaunch => DeviceRuntime.StreamTailLaunch;

    /// <summary>Special device stream for fire-and-forget child kernel launches.</summary>
    /// <remarks>
    /// <para>Result: opaque handle representing CUDA's <c>cudaStreamFireAndForget</c>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaStreamFireAndForget")]
    public static cudaStream_t cudaStreamFireAndForget => DeviceRuntime.StreamFireAndForget;

    /// <summary>
    /// Launches <paramref name="kernel"/> on the specified <paramref name="stream"/> with dynamic shared memory.
    /// Inside a kernel, non-tail launches run to completion immediately on their own threads (one order CUDA permits;
    /// callers must not rely on child results being visible to the parent).
    /// </summary>
    /// <param name="grid">The grid dimensions.</param>
    /// <param name="block">The block dimensions.</param>
    /// <param name="sharedBytes">Dynamic shared memory size in bytes per block.</param>
    /// <param name="stream">Target launch stream.</param>
    /// <param name="kernel">Kernel body to run in each thread.</param>
    /// <remarks>
    /// <para>
    /// Inside a kernel, invalid dimensions, configurations, streams, or queue exhaustion do not throw; they store
    /// the corresponding <see cref="cudaError_t"/> in the calling thread's last error. Tail launches run in FIFO
    /// order after the parent grid completes.
    /// </para>
    /// <para>Result: one valid CUDA execution order; parent state and shared memory remain isolated from children.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("<<<grid, block, sharedBytes, stream>>>")]
    public static void launch(dim3 grid, dim3 block, int sharedBytes, cudaStream_t stream, Action kernel) =>
        DeviceRuntime.Launch(grid, block, sharedBytes, stream, kernel);

    /// <summary>Allocates a 64-byte-aligned parameter buffer from the device heap for <see cref="cudaLaunchDevice"/>.</summary>
    /// <param name="alignment">Ignored; CUDA always aligns parameter buffers to 64 bytes.</param>
    /// <param name="size">Buffer size in bytes.</param>
    /// <returns>Pointer to the allocated buffer, or <see langword="null"/> if the device heap is exhausted.</returns>
    /// <remarks>
    /// <para>The buffer is freed automatically after the launch consuming it completes.</para>
    /// <para>Result: 64-byte-aligned device heap allocation.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaGetParameterBuffer")]
    public static unsafe void* cudaGetParameterBuffer(nuint alignment, nuint size)
    {
        _ = alignment;
        return DeviceRuntime.AllocateParameterBuffer(size);
    }

    /// <summary>Launches <paramref name="kernel"/> with <paramref name="parameterBuffer"/> on the specified stream.</summary>
    /// <param name="kernel">Delegate invoked with <paramref name="parameterBuffer"/> cast to <see cref="nint"/>.</param>
    /// <param name="parameterBuffer">Parameter buffer pointer passed to <paramref name="kernel"/> and freed after launch completion.</param>
    /// <param name="gridDimension">Grid dimensions.</param>
    /// <param name="blockDimension">Block dimensions.</param>
    /// <param name="sharedMemSize">Dynamic shared memory size in bytes per block.</param>
    /// <param name="stream">Target launch stream.</param>
    /// <returns>A <see cref="cudaError_t"/> value cast to <see cref="int"/>.</returns>
    /// <remarks>
    /// <para>Result: returns 0 on success or 1, 9, 98, 400, or 701 on validation failure.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaLaunchDevice")]
    public static unsafe int cudaLaunchDevice(
        Action<nint>? kernel,
        void* parameterBuffer,
        dim3 gridDimension,
        dim3 blockDimension,
        uint sharedMemSize,
        cudaStream_t stream) =>
        DeviceRuntime.LaunchDevice(kernel, parameterBuffer, gridDimension, blockDimension, sharedMemSize, stream);

    /// <summary>Queries a device attribute value for device ordinal 0.</summary>
    /// <param name="value">Receives the attribute value, or 0 on error.</param>
    /// <param name="attr">The <see cref="cudaDeviceAttr"/> identifier to query.</param>
    /// <param name="device">Device ordinal; only 0 is valid.</param>
    /// <returns>0 on success, 101 for invalid device, or 1 for unsupported attribute.</returns>
    /// <remarks>
    /// <para>Result: exact values of the compute capability 9.0 device limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "Device Management", <c>cudaDeviceGetAttribute</c>.</para>
    /// </remarks>
    [CudaName("cudaDeviceGetAttribute")]
    public static int cudaDeviceGetAttribute(out int value, cudaDeviceAttr attr, int device) =>
        DeviceRuntime.GetDeviceAttribute(out value, attr, device);

    /// <summary>Returns the device cache configuration (<see cref="cudaFuncCache.cudaFuncCachePreferNone"/>).</summary>
    /// <param name="pCacheConfig">Receives <see cref="cudaFuncCache.cudaFuncCachePreferNone"/>.</param>
    /// <returns>Always 0 (<c>cudaSuccess</c>).</returns>
    /// <remarks>
    /// <para>Result: always writes <see cref="cudaFuncCache.cudaFuncCachePreferNone"/>.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Device Management", <c>cudaDeviceGetCacheConfig</c>.</para>
    /// </remarks>
    [CudaName("cudaDeviceGetCacheConfig")]
    public static int cudaDeviceGetCacheConfig(out cudaFuncCache pCacheConfig)
    {
        pCacheConfig = cudaFuncCache.cudaFuncCachePreferNone;
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Queries a device runtime limit value.</summary>
    /// <param name="pValue">Receives the limit value, or 0 on error.</param>
    /// <param name="limit">The <see cref="cudaLimit"/> identifier to query.</param>
    /// <returns>0 on success, or 215 (<c>cudaErrorUnsupportedLimit</c>) for other limits.</returns>
    /// <remarks>
    /// <para>Result: reports PrintfFifoSize (1048576), MallocHeapSize (default 8388608, configurable via <see cref="cudaDeviceSetLimit"/>), and DevRuntimePendingLaunchCount (2048).</para>
    /// <para>Source: CUDA Runtime API 13.5, "Device Management", <c>cudaDeviceGetLimit</c>.</para>
    /// </remarks>
    [CudaName("cudaDeviceGetLimit")]
    public static int cudaDeviceGetLimit(out nuint pValue, cudaLimit limit) =>
        DeviceRuntime.GetDeviceLimit(out pValue, limit);

    /// <summary>Sets a device runtime resource limit.</summary>
    /// <param name="limit">The <see cref="cudaLimit"/> identifier to configure.</param>
    /// <param name="value">The requested limit value in bytes.</param>
    /// <returns>0 on success, 1 (<c>cudaErrorInvalidValue</c>) if <paramref name="value"/> exceeds <see cref="long.MaxValue"/> or the device heap is already reserved, or 215 (<c>cudaErrorUnsupportedLimit</c>) for unsupported limits.</returns>
    /// <remarks>
    /// <para>
    /// Supports <see cref="cudaLimit.cudaLimitMallocHeapSize"/> (default 8388608 bytes). The first allocation from the
    /// device heap reserves it. From then on the size can't be changed: the call returns
    /// <see cref="cudaError_t.cudaErrorInvalidValue"/> and changes nothing.
    /// </para>
    /// <para>Result: exact limit update for <see cref="cudaLimit.cudaLimitMallocHeapSize"/>; returns <see cref="cudaError_t.cudaErrorUnsupportedLimit"/> for other limits.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Device Management", <c>cudaDeviceSetLimit</c>.</para>
    /// </remarks>
    [CudaName("cudaDeviceSetLimit")]
    public static int cudaDeviceSetLimit(cudaLimit limit, nuint value) =>
        DeviceRuntime.SetDeviceLimit(limit, value);

    /// <summary>Returns the calling thread's last error and resets it to 0.</summary>
    /// <returns>The calling thread's last <see cref="cudaError_t"/> code as <see cref="int"/>.</returns>
    /// <remarks>
    /// <para>Result: exact per-thread last-error read-and-clear semantics.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Error Handling", <c>cudaGetLastError</c>.</para>
    /// </remarks>
    [CudaName("cudaGetLastError")]
    public static int cudaGetLastError() => DeviceRuntime.GetLastError();

    /// <summary>Returns the calling thread's last error without resetting it.</summary>
    /// <returns>The calling thread's last <see cref="cudaError_t"/> code as <see cref="int"/>.</returns>
    /// <remarks>
    /// <para>Result: exact per-thread last-error peek semantics.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Error Handling", <c>cudaPeekAtLastError</c>.</para>
    /// </remarks>
    [CudaName("cudaPeekAtLastError")]
    public static int cudaPeekAtLastError() => DeviceRuntime.PeekAtLastError();

    /// <summary>Returns a description string for the given CUDA error code.</summary>
    /// <param name="error">Numeric <see cref="cudaError_t"/> value.</param>
    /// <returns><c>"no error"</c> for 0, the enum name for known codes, or <c>"unrecognized error code"</c>.</returns>
    /// <remarks>
    /// <para>Result: exact strings as listed under the return value.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Error Handling", <c>cudaGetErrorString</c>.</para>
    /// </remarks>
    [CudaName("cudaGetErrorString")]
    public static string cudaGetErrorString(int error) => DeviceRuntime.GetErrorString(error);

    /// <summary>Returns the number of devices (always 1).</summary>
    /// <param name="count">Receives 1.</param>
    /// <returns>Always 0 (<c>cudaSuccess</c>).</returns>
    /// <remarks>
    /// <para>Result: always writes 1.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Device Management", <c>cudaGetDeviceCount</c>.</para>
    /// </remarks>
    [CudaName("cudaGetDeviceCount")]
    public static int cudaGetDeviceCount(out int count)
    {
        count = 1;
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Returns the active device ordinal (always 0).</summary>
    /// <param name="device">Receives 0.</param>
    /// <returns>Always 0 (<c>cudaSuccess</c>).</returns>
    /// <remarks>
    /// <para>Result: always writes 0.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Device Management", <c>cudaGetDevice</c>.</para>
    /// </remarks>
    [CudaName("cudaGetDevice")]
    public static int cudaGetDevice(out int device)
    {
        device = 0;
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Creates a non-blocking stream scoped to the current grid.</summary>
    /// <param name="pStream">Receives the new stream handle, or <see langword="default"/> on error.</param>
    /// <param name="flags">Must equal <see cref="cudaStreamNonBlocking"/> (1).</param>
    /// <returns>0 on success, or 1 (<c>cudaErrorInvalidValue</c>) if <paramref name="flags"/> is not 1.</returns>
    /// <remarks>
    /// <para>Result: exact grid-scoped stream creation and flag validation.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Stream Management"; CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaStreamCreateWithFlags")]
    public static int cudaStreamCreateWithFlags(out cudaStream_t pStream, uint flags) =>
        DeviceRuntime.CreateStream(out pStream, flags);

    /// <summary>Destroys a stream previously created in the current grid.</summary>
    /// <param name="stream">Stream handle to destroy.</param>
    /// <returns>0 on success, or 400 (<c>cudaErrorInvalidResourceHandle</c>) for special, unknown, foreign, or destroyed handles.</returns>
    /// <remarks>
    /// <para>Result: exact grid-scoped stream destruction.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Stream Management"; CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaStreamDestroy")]
    public static int cudaStreamDestroy(cudaStream_t stream) => DeviceRuntime.DestroyStream(stream);

    /// <summary>Makes a stream wait on an event with default flags (0); work is already ordered sequentially in this library.</summary>
    /// <param name="stream">Valid stream handle in the current grid.</param>
    /// <param name="eventHandle">Valid event handle in the current grid.</param>
    /// <returns>0 on success or 400 for invalid handles.</returns>
    /// <remarks>
    /// <para>Result: exact handle validation; wait completes immediately because execution is in order.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Stream Management", <c>cudaStreamWaitEvent</c>.</para>
    /// </remarks>
    [CudaName("cudaStreamWaitEvent")]
    public static int cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t eventHandle) =>
        DeviceRuntime.StreamWaitEvent(stream, eventHandle, 0u);

    /// <summary>Makes future work on <paramref name="stream"/> wait for <paramref name="eventHandle"/> with explicit <paramref name="flags"/>.</summary>
    /// <param name="stream">Valid stream handle in the current grid.</param>
    /// <param name="eventHandle">Valid event handle in the current grid.</param>
    /// <param name="flags">Must be 0.</param>
    /// <returns>0 on success, 1 for non-zero flags, or 400 for invalid handles.</returns>
    /// <remarks>
    /// <para>Result: exact handle and flag validation; wait completes immediately because execution is in order.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Stream Management", <c>cudaStreamWaitEvent</c>.</para>
    /// </remarks>
    [CudaName("cudaStreamWaitEvent")]
    public static int cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t eventHandle, uint flags) =>
        DeviceRuntime.StreamWaitEvent(stream, eventHandle, flags);

    /// <summary>Creates a timing-disabled event scoped to the current grid.</summary>
    /// <param name="eventHandle">Receives the new event handle, or <see langword="default"/> on error.</param>
    /// <param name="flags">Must include <see cref="cudaEventDisableTiming"/> (0x02) and must not include <see cref="cudaEventInterprocess"/> (0x04).</param>
    /// <returns>0 for flags 0x02 or 0x03, or 1 (<c>cudaErrorInvalidValue</c>) otherwise.</returns>
    /// <remarks>
    /// <para>Result: exact grid-scoped event creation and flag validation.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Event Management"; CUDA Programming Guide 13.5, "Dynamic Parallelism".</para>
    /// </remarks>
    [CudaName("cudaEventCreateWithFlags")]
    public static int cudaEventCreateWithFlags(out cudaEvent_t eventHandle, uint flags) =>
        DeviceRuntime.CreateEvent(out eventHandle, flags);

    /// <summary>Records an event in a stream; work is already ordered sequentially in this library.</summary>
    /// <param name="eventHandle">Valid event handle in the current grid.</param>
    /// <param name="stream">Valid stream handle in the current grid.</param>
    /// <returns>0 on success, or 400 for invalid handles.</returns>
    /// <remarks>
    /// <para>Result: exact handle validation.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Event Management", <c>cudaEventRecord</c>.</para>
    /// </remarks>
    [CudaName("cudaEventRecord")]
    public static int cudaEventRecord(cudaEvent_t eventHandle, cudaStream_t stream = default) =>
        DeviceRuntime.RecordEvent(eventHandle, stream);

    /// <summary>Destroys an event previously created in the current grid.</summary>
    /// <param name="eventHandle">Event handle to destroy.</param>
    /// <returns>0 on success, or 400 (<c>cudaErrorInvalidResourceHandle</c>) for unknown, foreign, or destroyed handles.</returns>
    /// <remarks>
    /// <para>Result: exact grid-scoped event destruction.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Event Management", <c>cudaEventDestroy</c>.</para>
    /// </remarks>
    [CudaName("cudaEventDestroy")]
    public static int cudaEventDestroy(cudaEvent_t eventHandle) => DeviceRuntime.DestroyEvent(eventHandle);

    /// <summary>Populates <paramref name="attr"/> with <c>maxThreadsPerBlock = 1024</c> and zeros elsewhere.</summary>
    /// <param name="attr">Receives the attributes, or <see langword="default"/> on error.</param>
    /// <param name="func">Kernel delegate to inspect.</param>
    /// <returns>0 on success, or 98 (<c>cudaErrorInvalidDeviceFunction</c>) if <paramref name="func"/> is <see langword="null"/>.</returns>
    /// <remarks>
    /// <para>Result: fixed attributes from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "Execution Control", <c>cudaFuncGetAttributes</c>.</para>
    /// </remarks>
    [CudaName("cudaFuncGetAttributes")]
    public static int cudaFuncGetAttributes(out cudaFuncAttributes attr, Action? func)
    {
        attr = default;
        if (func is null)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidDeviceFunction);
        }

        attr.maxThreadsPerBlock = DeviceRuntime.MaxThreadsPerBlock;
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Copies <paramref name="count"/> bytes between device buffers immediately on a valid stream.</summary>
    /// <param name="dst">Destination pointer (must not point into shared memory when <paramref name="count"/> &gt; 0).</param>
    /// <param name="src">Source pointer (must not point into shared memory when <paramref name="count"/> &gt; 0).</param>
    /// <param name="count">Byte count to copy.</param>
    /// <param name="kind">Must be <c>cudaMemcpyDeviceToDevice</c> or <c>cudaMemcpyDefault</c>.</param>
    /// <param name="stream">Target stream handle.</param>
    /// <returns>0 on success, 1 on null or shared pointer, 21 on invalid kind, or 400 on invalid stream.</returns>
    /// <remarks>
    /// <para>Result: exact byte copy performed synchronously at the call.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Memory Management", <c>cudaMemcpyAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpyAsync")]
    public static unsafe int cudaMemcpyAsync(
        void* dst,
        void* src,
        nuint count,
        cudaMemcpyKind kind,
        cudaStream_t stream = default)
    {
        if (!DeviceRuntime.IsValidRuntimeStream(stream))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (!DeviceRuntime.IsSupportedDeviceCopyKind(kind))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidMemcpyDirection);
        }

        if (count == 0)
        {
            return (int)cudaError_t.cudaSuccess;
        }

        if (dst is null || src is null || DeviceRuntime.IsSharedPointer((nint)dst) || DeviceRuntime.IsSharedPointer((nint)src))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        NativeMemory.Copy(src, dst, count);
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Copies a 2D pitched region between device buffers immediately on a valid stream.</summary>
    /// <param name="dst">Destination pointer.</param>
    /// <param name="dpitch">Destination row pitch in bytes.</param>
    /// <param name="src">Source pointer.</param>
    /// <param name="spitch">Source row pitch in bytes.</param>
    /// <param name="width">Row width in bytes.</param>
    /// <param name="height">Number of rows.</param>
    /// <param name="kind">Must be <c>cudaMemcpyDeviceToDevice</c> or <c>cudaMemcpyDefault</c>.</param>
    /// <param name="stream">Target stream handle.</param>
    /// <returns>0 on success, 1 on null or shared pointer, 12 if width exceeds either pitch, 21 on invalid kind, or 400 on invalid stream.</returns>
    /// <remarks>
    /// <para>Result: exact pitched 2D copy performed synchronously at the call.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Memory Management", <c>cudaMemcpy2DAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy2DAsync")]
    public static unsafe int cudaMemcpy2DAsync(
        void* dst,
        nuint dpitch,
        void* src,
        nuint spitch,
        nuint width,
        nuint height,
        cudaMemcpyKind kind,
        cudaStream_t stream = default)
    {
        if (!DeviceRuntime.IsValidRuntimeStream(stream))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (!DeviceRuntime.IsSupportedDeviceCopyKind(kind))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidMemcpyDirection);
        }

        if (width > dpitch || width > spitch)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidPitchValue);
        }

        if (width == 0 || height == 0)
        {
            return (int)cudaError_t.cudaSuccess;
        }

        if (dst is null || src is null || DeviceRuntime.IsSharedPointer((nint)dst) || DeviceRuntime.IsSharedPointer((nint)src))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var dstRow = (byte*)dst;
        var srcRow = (byte*)src;
        for (nuint row = 0; row < height; row++)
        {
            NativeMemory.Copy(srcRow, dstRow, width);
            dstRow += dpitch;
            srcRow += spitch;
        }

        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Fills <paramref name="count"/> bytes with <paramref name="value"/> converted to <see cref="byte"/>.</summary>
    /// <param name="devPtr">Destination pointer.</param>
    /// <param name="value">Byte fill value.</param>
    /// <param name="count">Number of bytes to fill.</param>
    /// <param name="stream">Target stream handle.</param>
    /// <returns>0 on success, 1 on null or shared pointer, or 400 on invalid stream.</returns>
    /// <remarks>
    /// <para>Result: exact fill performed synchronously at the call.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Memory Management", <c>cudaMemsetAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemsetAsync")]
    public static unsafe int cudaMemsetAsync(void* devPtr, int value, nuint count, cudaStream_t stream = default)
    {
        if (!DeviceRuntime.IsValidRuntimeStream(stream))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (count == 0)
        {
            return (int)cudaError_t.cudaSuccess;
        }

        if (devPtr is null || DeviceRuntime.IsSharedPointer((nint)devPtr))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        NativeMemory.Fill(devPtr, count, unchecked((byte)value));
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Fills a 2D pitched region with <paramref name="value"/> converted to <see cref="byte"/>.</summary>
    /// <param name="devPtr">Destination pointer.</param>
    /// <param name="pitch">Row pitch in bytes.</param>
    /// <param name="value">Byte fill value.</param>
    /// <param name="width">Bytes to fill per row.</param>
    /// <param name="height">Number of rows.</param>
    /// <param name="stream">Target stream handle.</param>
    /// <returns>0 on success, 1 on width &gt; pitch, null, or shared pointer, or 400 on invalid stream.</returns>
    /// <remarks>
    /// <para>Result: exact pitched 2D fill performed synchronously at the call.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Memory Management", <c>cudaMemset2DAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemset2DAsync")]
    public static unsafe int cudaMemset2DAsync(
        void* devPtr,
        nuint pitch,
        int value,
        nuint width,
        nuint height,
        cudaStream_t stream = default)
    {
        if (!DeviceRuntime.IsValidRuntimeStream(stream))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (width > pitch)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        if (width == 0 || height == 0)
        {
            return (int)cudaError_t.cudaSuccess;
        }

        if (devPtr is null || DeviceRuntime.IsSharedPointer((nint)devPtr))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var fillByte = unchecked((byte)value);
        var rowPtr = (byte*)devPtr;
        for (nuint row = 0; row < height; row++)
        {
            NativeMemory.Fill(rowPtr, width, fillByte);
            rowPtr += pitch;
        }

        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Fills a 3D pitched region with <paramref name="value"/> converted to <see cref="byte"/>.</summary>
    /// <param name="pitchedDevPtr">Destination pitched pointer descriptor.</param>
    /// <param name="value">Byte fill value.</param>
    /// <param name="extent">Width in bytes, height in rows, and depth in slices.</param>
    /// <param name="stream">Target stream handle.</param>
    /// <returns>0 on success, 1 on width &gt; pitch, null, or shared pointer, or 400 on invalid stream.</returns>
    /// <remarks>
    /// <para>Result: exact pitched 3D fill performed synchronously at the call.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Memory Management", <c>cudaMemset3DAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemset3DAsync")]
    public static unsafe int cudaMemset3DAsync(
        cudaPitchedPtr pitchedDevPtr,
        int value,
        cudaExtent extent,
        cudaStream_t stream = default)
    {
        if (!DeviceRuntime.IsValidRuntimeStream(stream))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidResourceHandle);
        }

        if (extent.width > pitchedDevPtr.pitch)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        if (extent.width == 0 || extent.height == 0 || extent.depth == 0)
        {
            return (int)cudaError_t.cudaSuccess;
        }

        if (pitchedDevPtr.ptr is null || DeviceRuntime.IsSharedPointer((nint)pitchedDevPtr.ptr))
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        var fillByte = unchecked((byte)value);
        var sliceStride = pitchedDevPtr.pitch * pitchedDevPtr.ysize;
        var slicePtr = (byte*)pitchedDevPtr.ptr;
        for (nuint slice = 0; slice < extent.depth; slice++)
        {
            var rowPtr = slicePtr;
            for (nuint row = 0; row < extent.height; row++)
            {
                NativeMemory.Fill(rowPtr, extent.width, fillByte);
                rowPtr += pitchedDevPtr.pitch;
            }

            slicePtr += sliceStride;
        }

        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Returns the CUDA runtime version number (<c>13050</c>).</summary>
    /// <param name="runtimeVersion">Receives <c>13050</c>.</param>
    /// <returns>Always 0 (<c>cudaSuccess</c>).</returns>
    /// <remarks>
    /// <para>Result: always writes <c>13050</c> (1000 * major + 10 * minor).</para>
    /// <para>Source: CUDA Runtime API 13.5, "Version Management", <c>cudaRuntimeGetVersion</c>.</para>
    /// </remarks>
    [CudaName("cudaRuntimeGetVersion")]
    public static int cudaRuntimeGetVersion(out int runtimeVersion)
    {
        runtimeVersion = DeviceRuntime.RuntimeVersion;
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Allocates <paramref name="size"/> bytes of memory of its own, outside the heap of <see cref="malloc"/>.</summary>
    /// <param name="devPtr">Receives a 256-byte-aligned pointer, or <see langword="null"/> on failure.</param>
    /// <param name="size">Requested byte count (0 allocates a unique freeable pointer).</param>
    /// <returns>0 on success, or 2 (<c>cudaErrorMemoryAllocation</c>) when the memory can't be allocated.</returns>
    /// <remarks>
    /// <para>The size isn't bound by <see cref="cudaLimit.cudaLimitMallocHeapSize"/>. Free the memory with <see cref="cudaFree"/>.</para>
    /// <para>Result: exact alignment and return codes.</para>
    /// <para>Source: CUDA Runtime API 13.5, "Memory Management", <c>cudaMalloc</c>; CUDA C++ Programming Guide, "Device Memory Accesses".</para>
    /// </remarks>
    [CudaName("cudaMalloc")]
    public static unsafe int cudaMalloc(out void* devPtr, nuint size)
    {
        devPtr = DeviceRuntime.AllocateHostMemory(size);
        return devPtr is null
            ? DeviceRuntime.RecordError((int)cudaError_t.cudaErrorMemoryAllocation)
            : (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Computes active blocks per multiprocessor for the package's compute capability 9.0 device profile.</summary>
    /// <param name="numBlocks">Receives the active block count, or 0 on error.</param>
    /// <param name="kernelFunc">Kernel delegate.</param>
    /// <param name="blockSize">Threads per block (must be positive).</param>
    /// <param name="dynamicSMemSize">Dynamic shared memory per block in bytes.</param>
    /// <returns>0 on success, 98 for null delegate, or 1 for non-positive <paramref name="blockSize"/>.</returns>
    /// <remarks>
    /// <para>Result: deterministic calculation from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "Occupancy"; CUDA Programming Guide 13.5, "Compute Capabilities".</para>
    /// </remarks>
    [CudaName("cudaOccupancyMaxActiveBlocksPerMultiprocessor")]
    public static int cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        out int numBlocks,
        Action? kernelFunc,
        int blockSize,
        nuint dynamicSMemSize)
    {
        numBlocks = 0;
        if (kernelFunc is null)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidDeviceFunction);
        }

        if (blockSize <= 0)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        numBlocks = DeviceRuntime.ComputeActiveBlocksPerMultiprocessor(blockSize, dynamicSMemSize);
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Computes a suggested minimum grid size and block size for maximum active occupancy.</summary>
    /// <param name="minGridSize">Receives the active block count for one multiprocessor, or 0 on error.</param>
    /// <param name="blockSize">Receives the chosen block size, or 0 on error.</param>
    /// <param name="kernelFunc">Kernel delegate.</param>
    /// <returns>0 on success or 98 for null delegate.</returns>
    /// <remarks>
    /// <para>Parameter order places <paramref name="minGridSize"/> before <paramref name="blockSize"/> per CUDA Runtime API.</para>
    /// <para>Result: deterministic calculation from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "High Level C++ APIs", <c>cudaOccupancyMaxPotentialBlockSize</c>.</para>
    /// </remarks>
    [CudaName("cudaOccupancyMaxPotentialBlockSize")]
    public static int cudaOccupancyMaxPotentialBlockSize(
        out int minGridSize,
        out int blockSize,
        Action? kernelFunc) =>
        cudaOccupancyMaxPotentialBlockSize(out minGridSize, out blockSize, kernelFunc, 0, 0);

    /// <summary>Computes a suggested minimum grid size and block size for <paramref name="kernelFunc"/> with dynamic shared memory.</summary>
    /// <remarks>
    /// <para>Parameter order places <paramref name="minGridSize"/> before <paramref name="blockSize"/> per CUDA Runtime API.</para>
    /// <para>Result: deterministic calculation from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "High Level C++ APIs", <c>cudaOccupancyMaxPotentialBlockSize</c>.</para>
    /// </remarks>
    [CudaName("cudaOccupancyMaxPotentialBlockSize")]
    public static int cudaOccupancyMaxPotentialBlockSize(
        out int minGridSize,
        out int blockSize,
        Action? kernelFunc,
        nuint dynamicSMemSize) =>
        cudaOccupancyMaxPotentialBlockSize(out minGridSize, out blockSize, kernelFunc, dynamicSMemSize, 0);

    /// <summary>Computes a suggested minimum grid size and block size for <paramref name="kernelFunc"/> with dynamic shared memory and block-size limit.</summary>
    /// <remarks>
    /// <para>Parameter order places <paramref name="minGridSize"/> before <paramref name="blockSize"/> per CUDA Runtime API.</para>
    /// <para>Result: deterministic calculation from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "High Level C++ APIs", <c>cudaOccupancyMaxPotentialBlockSize</c>.</para>
    /// </remarks>
    [CudaName("cudaOccupancyMaxPotentialBlockSize")]
    public static int cudaOccupancyMaxPotentialBlockSize(
        out int minGridSize,
        out int blockSize,
        Action? kernelFunc,
        nuint dynamicSMemSize,
        int blockSizeLimit)
    {
        minGridSize = 0;
        blockSize = 0;
        if (kernelFunc is null)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidDeviceFunction);
        }

        if (blockSizeLimit < 0)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        blockSize = DeviceRuntime.ComputePotentialBlockSize(blockSizeLimit);
        minGridSize = DeviceRuntime.ComputeActiveBlocksPerMultiprocessor(blockSize, dynamicSMemSize);
        return (int)cudaError_t.cudaSuccess;
    }

    /// <summary>Computes a suggested minimum grid size and block size with block-size-dependent dynamic shared memory.</summary>
    /// <param name="minGridSize">Receives the active block count for one multiprocessor, or 0 on error.</param>
    /// <param name="blockSize">Receives the chosen block size, or 0 on error.</param>
    /// <param name="kernelFunc">Kernel delegate.</param>
    /// <param name="blockSizeToDynamicSMemSize">Delegate returning dynamic shared memory bytes for a candidate block size.</param>
    /// <returns>0 on success, 98 for null kernel delegate, or 1 for null sizing delegate.</returns>
    /// <remarks>
    /// <para>Parameter order places <paramref name="minGridSize"/> before <paramref name="blockSize"/> per CUDA Runtime API.</para>
    /// <para>Result: deterministic calculation from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "High Level C++ APIs", <c>cudaOccupancyMaxPotentialBlockSizeVariableSMem</c>.</para>
    /// </remarks>
    [CudaName("cudaOccupancyMaxPotentialBlockSizeVariableSMem")]
    public static int cudaOccupancyMaxPotentialBlockSizeVariableSMem(
        out int minGridSize,
        out int blockSize,
        Action? kernelFunc,
        Func<int, nuint>? blockSizeToDynamicSMemSize) =>
        cudaOccupancyMaxPotentialBlockSizeVariableSMem(out minGridSize, out blockSize, kernelFunc, blockSizeToDynamicSMemSize, 0);

    /// <summary>Computes a suggested minimum grid size and block size with block-size-dependent dynamic shared memory and block-size limit.</summary>
    /// <remarks>
    /// <para>Parameter order places <paramref name="minGridSize"/> before <paramref name="blockSize"/> per CUDA Runtime API.</para>
    /// <para>Result: deterministic calculation from the compute capability 9.0 limits in the CUDA C++ Programming Guide, "Compute Capabilities".</para>
    /// <para>Source: CUDA Runtime API 13.5, "High Level C++ APIs", <c>cudaOccupancyMaxPotentialBlockSizeVariableSMem</c>.</para>
    /// </remarks>
    [CudaName("cudaOccupancyMaxPotentialBlockSizeVariableSMem")]
    public static int cudaOccupancyMaxPotentialBlockSizeVariableSMem(
        out int minGridSize,
        out int blockSize,
        Action? kernelFunc,
        Func<int, nuint>? blockSizeToDynamicSMemSize,
        int blockSizeLimit)
    {
        minGridSize = 0;
        blockSize = 0;
        if (kernelFunc is null)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidDeviceFunction);
        }

        if (blockSizeToDynamicSMemSize is null || blockSizeLimit < 0)
        {
            return DeviceRuntime.RecordError((int)cudaError_t.cudaErrorInvalidValue);
        }

        blockSize = DeviceRuntime.ComputePotentialBlockSize(blockSizeLimit);
        var dynamicSMemSize = blockSizeToDynamicSMemSize(blockSize);
        minGridSize = DeviceRuntime.ComputeActiveBlocksPerMultiprocessor(blockSize, dynamicSMemSize);
        return (int)cudaError_t.cudaSuccess;
    }
}
