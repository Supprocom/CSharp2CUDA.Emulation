namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Returns the maximum expected arrival count supported by <see cref="__mbarrier_t"/> (1048575).</summary>
    /// <remarks>
    /// <para>Result: exact (<c>2^20 - 1</c>).</para>
    /// <para>Source: PTX ISA 9.5, <c>mbarrier</c> <c>.layout::v0</c>; CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_maximum_count")]
    public static uint __mbarrier_maximum_count() => BlockSyncState.MaximumExpectedCount;

    /// <summary>Initializes an <see cref="__mbarrier_t"/> object in shared memory with expected arrival count and phase 0.</summary>
    /// <remarks>
    /// <para>
    /// Result: exact. Throws <see cref="InvalidOperationException"/> if <paramref name="bar"/> is not in shared memory
    /// or if <paramref name="expected_count"/> is 0 or exceeds 1048575.
    /// </para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.init</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_init")]
    public static void __mbarrier_init(ref __mbarrier_t bar, uint expected_count) =>
        BlockSyncState.For(CudaThread.Current.Block).InitBarrier(ref bar, expected_count, completion: null);

    /// <summary>Invalidates an initialized <see cref="__mbarrier_t"/> object in shared memory.</summary>
    /// <remarks>
    /// <para>Result: exact; subsequent operations before re-initialization throw <see cref="InvalidOperationException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.inval</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_inval")]
    public static void __mbarrier_inval(ref __mbarrier_t bar) =>
        BlockSyncState.For(CudaThread.Current.Block).InvalidateBarrier(ref bar);

    /// <summary>Arrives once on the barrier and returns a token identifying the phase before the call.</summary>
    /// <remarks>
    /// <para>Result: exact; the returned token records the pending count prior to this arrive-on (R3 #32).</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.arrive</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_arrive")]
    public static __mbarrier_token_t __mbarrier_arrive(ref __mbarrier_t bar) =>
        BlockSyncState.For(CudaThread.Current.Block).Arrive(ref bar, 1, drop: false, txCount: 0, "__mbarrier_arrive");

    /// <summary>Arrives once on the barrier and decrements the expected count for subsequent phases.</summary>
    /// <remarks>
    /// <para>Result: exact; the returned token records the pending count prior to this arrive-on (R3 #32).</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.arrive_drop</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_arrive_and_drop")]
    public static __mbarrier_token_t __mbarrier_arrive_and_drop(ref __mbarrier_t bar) =>
        BlockSyncState.For(CudaThread.Current.Block).Arrive(ref bar, 1, drop: true, txCount: 0, "__mbarrier_arrive_and_drop");

    /// <summary>Returns the pending arrival count recorded in <paramref name="token"/> prior to the arrive-on that produced it.</summary>
    /// <remarks>
    /// <para>Deprecated in CUDA 11.1; retained for compatibility and returns the count prior to the arrive-on (R3 #32).</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c> (deprecated CUDA 11.1; R3 #32).</para>
    /// </remarks>
    [CudaName("__mbarrier_pending_count")]
    public static uint __mbarrier_pending_count(__mbarrier_token_t token) =>
        BlockSyncState.GetTokenPendingCount(token);

    /// <summary>Tests without blocking whether the phase named by <paramref name="token"/> has completed.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if <paramref name="token"/> is older than the preceding phase.</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.test_wait</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_test_wait")]
    public static bool __mbarrier_test_wait(ref __mbarrier_t bar, __mbarrier_token_t token) =>
        BlockSyncState.For(CudaThread.Current.Block).TestWait(ref bar, token);

    /// <summary>Tests without blocking whether the preceding phase had parity <paramref name="phase_parity"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (<see langword="true"/> when <paramref name="phase_parity"/> differs from the current phase parity).</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.test_wait.parity</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_test_wait_parity")]
    public static bool __mbarrier_test_wait_parity(ref __mbarrier_t bar, bool phase_parity) =>
        BlockSyncState.For(CudaThread.Current.Block).TestWaitParity(ref bar, phase_parity);

    /// <summary>Waits up to <paramref name="max_sleep_nanosec"/> for the phase named by <paramref name="token"/> to complete.</summary>
    /// <remarks>
    /// <para>
    /// Returns <see langword="false"/> after <paramref name="max_sleep_nanosec"/> at the latest (1 ms OS timer granularity).
    /// Throws <see cref="InvalidOperationException"/> if every unfinished thread spins without progress for 1000 returns in a row.
    /// </para>
    /// <para>Result: exact completion test; sleep bounded by OS timer granularity.</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.try_wait</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_try_wait")]
    public static bool __mbarrier_try_wait(ref __mbarrier_t bar, __mbarrier_token_t token, uint max_sleep_nanosec) =>
        BlockSyncState.For(CudaThread.Current.Block).TryWait(ref bar, token, max_sleep_nanosec);

    /// <summary>Waits up to <paramref name="max_sleep_nanosec"/> for the phase with parity <paramref name="phase_parity"/> to complete.</summary>
    /// <remarks>
    /// <para>
    /// Returns <see langword="false"/> after <paramref name="max_sleep_nanosec"/> at the latest (1 ms OS timer granularity).
    /// Throws <see cref="InvalidOperationException"/> if every unfinished thread spins without progress for 1000 returns in a row.
    /// </para>
    /// <para>Result: exact completion test; sleep bounded by OS timer granularity.</para>
    /// <para>Source: CUDA C++ Programming Guide, <c>&lt;cuda_awbarrier_primitives.h&gt;</c>; PTX ISA 9.5, <c>mbarrier.try_wait.parity</c>.</para>
    /// </remarks>
    [CudaName("__mbarrier_try_wait_parity")]
    public static bool __mbarrier_try_wait_parity(ref __mbarrier_t bar, bool phase_parity, uint max_sleep_nanosec) =>
        BlockSyncState.For(CudaThread.Current.Block).TryWaitParity(ref bar, phase_parity, max_sleep_nanosec);
}
