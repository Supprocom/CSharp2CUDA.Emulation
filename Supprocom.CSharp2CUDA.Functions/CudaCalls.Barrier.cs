namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Initializes a <see cref="CudaBarrier"/> object in shared memory with the expected arrival count.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if not in shared memory or out of range <c>1..1048575</c>.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>init(cuda::barrier*, ptrdiff_t)</c>.</para>
    /// </remarks>
    [CudaName("init")]
    public static void init(ref CudaBarrier bar, long expected) =>
        InitCudaBarrier(ref bar, expected, completion: null);

    /// <summary>Initializes a <see cref="CudaBarrier"/> object in shared memory with an expected arrival count and completion delegate.</summary>
    /// <remarks>
    /// <para>
    /// The completion delegate is stored beside the shared-memory barrier keyed by its address and cleared at block end.
    /// It runs once per phase on the last arriving thread before any waiter proceeds.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>init(cuda::barrier*, ptrdiff_t)</c> and completion function.</para>
    /// </remarks>
    [CudaName("init")]
    public static void init(ref CudaBarrier bar, long expected, Action completion) =>
        InitCudaBarrier(ref bar, expected, completion);

    /// <summary>Returns a reference to the underlying <see cref="__mbarrier_t"/> native handle of a <see cref="CudaBarrier"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if <paramref name="bar"/> is not in shared memory.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::device::barrier_native_handle</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::barrier_native_handle")]
    public static ref __mbarrier_t barrier_native_handle(ref CudaBarrier bar)
    {
        if (!SharedMemory.Contains(in bar))
        {
            throw new InvalidOperationException("cuda::device::barrier_native_handle requires a barrier in shared memory.");
        }

        return ref bar._native;
    }

    private static void InitCudaBarrier(ref CudaBarrier bar, long expected, Action? completion)
    {
        if (expected < 1 || expected > BlockSyncState.MaximumExpectedCount)
        {
            throw new InvalidOperationException(
                $"cuda::barrier init expected count must be between 1 and {BlockSyncState.MaximumExpectedCount}, got {expected}.");
        }

        BlockSyncState.For(CudaThread.Current.Block).InitBarrier(ref bar._native, (uint)expected, completion);
    }
}
