namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const int TensorMapByteSize = 128;

    /// <summary>PTX tag value for relaxed memory ordering.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::sem_relaxed</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::sem_relaxed")]
    public static sem_relaxed_t sem_relaxed => default;

    /// <summary>PTX tag value for acquire memory ordering.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::sem_acquire</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::sem_acquire")]
    public static sem_acquire_t sem_acquire => default;

    /// <summary>PTX tag value for release memory ordering.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::sem_release</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::sem_release")]
    public static sem_release_t sem_release => default;

    /// <summary>PTX tag value for acquire-release memory ordering.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::sem_acq_rel</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::sem_acq_rel")]
    public static sem_acq_rel_t sem_acq_rel => default;

    /// <summary>PTX tag value for CTA (thread block) scope.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::scope_cta</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::scope_cta")]
    public static scope_cta_t scope_cta => default;

    /// <summary>PTX tag value for thread block cluster scope.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::scope_cluster</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::scope_cluster")]
    public static scope_cluster_t scope_cluster => default;

    /// <summary>PTX tag value for system scope.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::scope_sys</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::scope_sys")]
    public static scope_sys_t scope_sys => default;

    /// <summary>PTX tag value for CTA shared memory state space.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::space_shared</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::space_shared")]
    public static space_shared_t space_shared => default;

    /// <summary>PTX tag value for cluster shared memory state space.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::space_cluster</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::space_cluster")]
    public static space_cluster_t space_cluster => default;

    /// <summary>PTX tag value for global memory state space.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::space_global</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::space_global")]
    public static space_global_t space_global => default;

    /// <summary>Arrives on <paramref name="bar"/> and adds <paramref name="tx_count"/> expected transaction bytes to the current phase.</summary>
    /// <remarks>
    /// <para>Result: exact; phase completes when both arrival count reaches 0 and expected transaction bytes equal completed bytes.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::device::barrier_arrive_tx</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::barrier_arrive_tx")]
    public static CudaBarrier.arrival_token barrier_arrive_tx(ref CudaBarrier bar, long arrive_count, long tx_count)
    {
        var token = BlockBarriers.Current
            .Arrive(ref bar._native, arrive_count, drop: false, tx_count, "cuda::device::barrier_arrive_tx");
        return new CudaBarrier.arrival_token(token);
    }

    /// <summary>Adds <paramref name="tx_count"/> expected transaction bytes to the current phase of <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::device::barrier_expect_tx</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::barrier_expect_tx")]
    public static void barrier_expect_tx(ref CudaBarrier bar, long tx_count) =>
        BlockBarriers.Current.ExpectTx(ref bar._native, tx_count);

    /// <summary>Copies <paramref name="bytes"/> bytes asynchronously and records completion on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact bytes copied eagerly with transaction completion tracked on <paramref name="bar"/>.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::memcpy_async</c>.</para>
    /// </remarks>
    [CudaName("cuda::memcpy_async")]
    public static unsafe void memcpy_async(void* destination, void* source, nuint bytes, ref CudaBarrier bar)
    {
        var sync = BlockBarriers.Current;
        sync.ExpectTx(ref bar._native, (long)bytes);
        if (bytes > 0)
        {
            Buffer.MemoryCopy(source, destination, (ulong)bytes, (ulong)bytes);
        }

        sync.CompleteTx(ref bar._native, (long)bytes);
    }

    /// <summary>Copies <paramref name="bytes"/>.size bytes asynchronously and records completion on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::memcpy_async</c>.</para>
    /// </remarks>
    [CudaName("cuda::memcpy_async")]
    public static unsafe void memcpy_async(void* destination, void* source, aligned_size_t bytes, ref CudaBarrier bar) =>
        memcpy_async(destination, source, bytes.size, ref bar);

    /// <summary>Issues a CTA-scoped async proxy fence in shared memory.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, <c>cuda::device::experimental::fence_proxy_async_shared_cta</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::fence_proxy_async_shared_cta")]
    public static void fence_proxy_async_shared_cta()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Commits all prior asynchronous bulk copy operations into a group.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence; bulk copies complete eagerly).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::cp_async_bulk_commit_group</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::cp_async_bulk_commit_group")]
    public static void cp_async_bulk_commit_group()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Waits until at most <paramref name="n"/> bulk copy groups have pending shared-memory reads.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence; bulk copies complete eagerly).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::cp_async_bulk_wait_group_read</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::cp_async_bulk_wait_group_read")]
    public static void cp_async_bulk_wait_group_read([CudaTemplateArgument] int n)
    {
        CudaThread.ThrowIfStopped();
        _ = n;
        Interlocked.MemoryBarrier();
    }

    /// <summary>Encodes a tiled 1-D through 5-D <see cref="CUtensorMap"/> descriptor on the host.</summary>
    /// <remarks>
    /// <para>
    /// Result: returns <c>0</c> (<c>CUDA_SUCCESS</c>) on valid input; throws <see cref="ArgumentException"/> for a rank,
    /// alignment, dimension, stride, box, element stride or mode outside CUDA's documented limits. The 64-byte alignment
    /// of <paramref name="tensorMap"/> itself is not checked, since C# cannot give it to a local or a field.
    /// </para>
    /// <para>Source: CUDA Driver API, <c>cuTensorMapEncodeTiled</c>; PTX ISA 9.5, "Tensors".</para>
    /// </remarks>
    [CudaName("cuTensorMapEncodeTiled")]
    public static unsafe int cuTensorMapEncodeTiled(
        out CUtensorMap tensorMap,
        CUtensorMapDataType tensorDataType,
        uint tensorRank,
        void* globalAddress,
        ulong* globalDim,
        ulong* globalStrides,
        uint* boxDim,
        uint* elementStrides,
        CUtensorMapInterleave interleave,
        CUtensorMapSwizzle swizzle,
        CUtensorMapL2promotion l2,
        CUtensorMapFloatOOBfill fill) =>
        TensorMapOps.EncodeTiled(
            out tensorMap,
            tensorDataType,
            tensorRank,
            globalAddress,
            globalDim,
            globalStrides,
            boxDim,
            elementStrides,
            interleave,
            swizzle,
            l2,
            fill);

    /// <summary>Copies a 1-D tensor tile from global to shared memory and reports completed bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled copy with OOB fill, interleave, and swizzle.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 1-D global-to-shared copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_1d_global_to_shared")]
    public static unsafe void cp_async_bulk_tensor_1d_global_to_shared(void* destination, CUtensorMap* tensor_map, int c0, ref CudaBarrier bar) =>
        BulkLoad(destination, tensor_map, [c0], ref bar._native);

    /// <summary>Copies a 2-D tensor tile from global to shared memory and reports completed bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled copy with OOB fill, interleave, and swizzle.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 2-D global-to-shared copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared")]
    public static unsafe void cp_async_bulk_tensor_2d_global_to_shared(void* destination, CUtensorMap* tensor_map, int c0, int c1, ref CudaBarrier bar) =>
        BulkLoad(destination, tensor_map, [c0, c1], ref bar._native);

    /// <summary>Copies a 3-D tensor tile from global to shared memory and reports completed bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled copy with OOB fill, interleave, and swizzle.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 3-D global-to-shared copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_3d_global_to_shared")]
    public static unsafe void cp_async_bulk_tensor_3d_global_to_shared(void* destination, CUtensorMap* tensor_map, int c0, int c1, int c2, ref CudaBarrier bar) =>
        BulkLoad(destination, tensor_map, [c0, c1, c2], ref bar._native);

    /// <summary>Copies a 4-D tensor tile from global to shared memory and reports completed bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled copy with OOB fill, interleave, and swizzle.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 4-D global-to-shared copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_4d_global_to_shared")]
    public static unsafe void cp_async_bulk_tensor_4d_global_to_shared(void* destination, CUtensorMap* tensor_map, int c0, int c1, int c2, int c3, ref CudaBarrier bar) =>
        BulkLoad(destination, tensor_map, [c0, c1, c2, c3], ref bar._native);

    /// <summary>Copies a 5-D tensor tile from global to shared memory and reports completed bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled copy with OOB fill, interleave, and swizzle.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 5-D global-to-shared copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_5d_global_to_shared")]
    public static unsafe void cp_async_bulk_tensor_5d_global_to_shared(void* destination, CUtensorMap* tensor_map, int c0, int c1, int c2, int c3, int c4, ref CudaBarrier bar) =>
        BulkLoad(destination, tensor_map, [c0, c1, c2, c3, c4], ref bar._native);

    /// <summary>Copies a 1-D tensor tile from shared to global memory, skipping out-of-bounds elements.</summary>
    /// <remarks>
    /// <para>Result: exact tiled store; throws <see cref="ArgumentException"/> if <paramref name="c0"/> is negative.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 1-D shared-to-global copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_1d_shared_to_global")]
    public static unsafe void cp_async_bulk_tensor_1d_shared_to_global(CUtensorMap* tensor_map, int c0, void* source) =>
        TensorMapOps.CopySharedToGlobal(tensor_map, [c0], source);

    /// <summary>Copies a 2-D tensor tile from shared to global memory, skipping out-of-bounds elements.</summary>
    /// <remarks>
    /// <para>Result: exact tiled store; throws <see cref="ArgumentException"/> if <paramref name="c0"/> is negative.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 2-D shared-to-global copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_2d_shared_to_global")]
    public static unsafe void cp_async_bulk_tensor_2d_shared_to_global(CUtensorMap* tensor_map, int c0, int c1, void* source) =>
        TensorMapOps.CopySharedToGlobal(tensor_map, [c0, c1], source);

    /// <summary>Copies a 3-D tensor tile from shared to global memory, skipping out-of-bounds elements.</summary>
    /// <remarks>
    /// <para>Result: exact tiled store; throws <see cref="ArgumentException"/> if <paramref name="c0"/> is negative.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 3-D shared-to-global copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_3d_shared_to_global")]
    public static unsafe void cp_async_bulk_tensor_3d_shared_to_global(CUtensorMap* tensor_map, int c0, int c1, int c2, void* source) =>
        TensorMapOps.CopySharedToGlobal(tensor_map, [c0, c1, c2], source);

    /// <summary>Copies a 4-D tensor tile from shared to global memory, skipping out-of-bounds elements.</summary>
    /// <remarks>
    /// <para>Result: exact tiled store; throws <see cref="ArgumentException"/> if <paramref name="c0"/> is negative.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 4-D shared-to-global copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_4d_shared_to_global")]
    public static unsafe void cp_async_bulk_tensor_4d_shared_to_global(CUtensorMap* tensor_map, int c0, int c1, int c2, int c3, void* source) =>
        TensorMapOps.CopySharedToGlobal(tensor_map, [c0, c1, c2, c3], source);

    /// <summary>Copies a 5-D tensor tile from shared to global memory, skipping out-of-bounds elements.</summary>
    /// <remarks>
    /// <para>Result: exact tiled store; throws <see cref="ArgumentException"/> if <paramref name="c0"/> is negative.</para>
    /// <para>Source: CUDA C++ Programming Guide 12.9, TMA 5-D shared-to-global copy.</para>
    /// </remarks>
    [CudaName("cuda::device::experimental::cp_async_bulk_tensor_5d_shared_to_global")]
    public static unsafe void cp_async_bulk_tensor_5d_shared_to_global(CUtensorMap* tensor_map, int c0, int c1, int c2, int c3, int c4, void* source) =>
        TensorMapOps.CopySharedToGlobal(tensor_map, [c0, c1, c2, c3, c4], source);

    /// <summary>Initializes a 64-bit shared-memory mbarrier via <c>cuda::ptx::mbarrier_init</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_init</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_init")]
    public static void mbarrier_init(ref ulong bar, uint count) =>
        __mbarrier_init(ref AtomicBits.As<ulong, __mbarrier_t>(ref bar), count);

    /// <summary>Arrives once on a 64-bit shared-memory mbarrier via <c>cuda::ptx::mbarrier_arrive</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_arrive</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_arrive")]
    public static ulong mbarrier_arrive(ref ulong bar) =>
        __mbarrier_arrive(ref AtomicBits.As<ulong, __mbarrier_t>(ref bar))._bits;

    /// <summary>Arrives once on a 64-bit shared-memory mbarrier expecting <paramref name="tx_count"/> transaction bytes.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_arrive_expect_tx</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_arrive_expect_tx")]
    public static ulong mbarrier_arrive_expect_tx<TSem, TScope, TSpace>(TSem sem, TScope scope, TSpace space, ref ulong bar, uint tx_count)
        where TSem : struct
        where TScope : struct
        where TSpace : struct =>
        mbarrier_arrive_expect_tx(sem, scope, space, ref bar, 1u, tx_count);

    /// <summary>Arrives <paramref name="arrive_count"/> times on a 64-bit shared-memory mbarrier expecting <paramref name="tx_count"/> transaction bytes.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_arrive_expect_tx</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_arrive_expect_tx")]
    public static ulong mbarrier_arrive_expect_tx<TSem, TScope, TSpace>(TSem sem, TScope scope, TSpace space, ref ulong bar, uint arrive_count, uint tx_count)
        where TSem : struct
        where TScope : struct
        where TSpace : struct
    {
        _ = sem;
        _ = scope;
        _ = space;
        return BlockBarriers.Current
            .Arrive(ref AtomicBits.As<ulong, __mbarrier_t>(ref bar), arrive_count, drop: false, tx_count, "cuda::ptx::mbarrier_arrive_expect_tx")
            ._bits;
    }

    /// <summary>Non-blocking wait test on a 64-bit shared-memory mbarrier using <paramref name="token"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_try_wait</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_try_wait")]
    public static bool mbarrier_try_wait(ref ulong bar, ulong token) =>
        __mbarrier_try_wait(ref AtomicBits.As<ulong, __mbarrier_t>(ref bar), new __mbarrier_token_t(token), max_sleep_nanosec: 0);

    /// <summary>Non-blocking parity wait test on a 64-bit shared-memory mbarrier.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_try_wait_parity</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_try_wait_parity")]
    public static bool mbarrier_try_wait_parity(ref ulong bar, bool phase_parity) =>
        __mbarrier_try_wait_parity(ref AtomicBits.As<ulong, __mbarrier_t>(ref bar), phase_parity, max_sleep_nanosec: 0);

    /// <summary>Non-blocking parity wait test on a 64-bit shared-memory mbarrier with explicit semantics and scope tags.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::mbarrier_try_wait_parity</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::mbarrier_try_wait_parity")]
    public static bool mbarrier_try_wait_parity<TSem, TScope>(TSem sem, TScope scope, ref ulong bar, bool phase_parity)
        where TSem : struct
        where TScope : struct
    {
        _ = sem;
        _ = scope;
        return mbarrier_try_wait_parity(ref bar, phase_parity);
    }

    /// <summary>Issues an mbarrier initialization fence at the requested scope.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::fence_mbarrier_init</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::fence_mbarrier_init")]
    public static void fence_mbarrier_init<TScope>(TScope scope)
        where TScope : struct
    {
        _ = scope;
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Issues a generic async proxy fence.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::fence_proxy_async</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::fence_proxy_async")]
    public static void fence_proxy_async()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Issues an async proxy fence scoped to <paramref name="space"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::fence_proxy_async</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::fence_proxy_async")]
    public static void fence_proxy_async<TSpace>(TSpace space)
        where TSpace : struct
    {
        _ = space;
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Issues an async proxy fence with explicit semantics, scope, and state space tags.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::fence_proxy_async</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::fence_proxy_async")]
    public static void fence_proxy_async<TSem, TScope, TSpace>(TSem sem, TScope scope, TSpace space)
        where TSem : struct
        where TScope : struct
        where TSpace : struct
    {
        _ = sem;
        _ = scope;
        _ = space;
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Issues a sync-restricted async-generic proxy fence.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::fence_proxy_async_generic_sync_restrict</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::fence_proxy_async_generic_sync_restrict")]
    public static void fence_proxy_async_generic_sync_restrict<TSem, TSpace, TScope>(TSem sem, TSpace space, TScope scope)
        where TSem : struct
        where TSpace : struct
        where TScope : struct
    {
        _ = sem;
        _ = space;
        _ = scope;
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Issues a tensormap-to-generic proxy fence.</summary>
    /// <remarks>
    /// <para>Result: exact (full processor memory fence).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::fence_proxy_tensormap_generic</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::fence_proxy_tensormap_generic")]
    public static void fence_proxy_tensormap_generic<TSem, TScope>(TSem sem, TScope scope)
        where TSem : struct
        where TScope : struct
    {
        _ = sem;
        _ = scope;
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Copies <paramref name="bytes"/> bytes between memory spaces via <c>cuda::ptx::cp_async_bulk</c>.</summary>
    /// <remarks>
    /// <para>Result: exact bytes copied eagerly; requires 16-byte alignment and multiple-of-16 size.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::cp_async_bulk</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::cp_async_bulk")]
    public static unsafe void cp_async_bulk<TSpaceDst, TSpaceSrc>(TSpaceDst dstSpace, TSpaceSrc srcSpace, void* destination, void* source, uint bytes)
        where TSpaceDst : struct
        where TSpaceSrc : struct
    {
        _ = dstSpace;
        _ = srcSpace;
        ValidateLinearBulk(destination, source, bytes);
        if (bytes > 0)
        {
            Buffer.MemoryCopy(source, destination, (ulong)bytes, (ulong)bytes);
        }

        Interlocked.MemoryBarrier();
    }

    /// <summary>Copies <paramref name="bytes"/> bytes via <c>cuda::ptx::cp_async_bulk</c> and completes transaction bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact bytes copied eagerly; completes <paramref name="bytes"/> transaction bytes on <paramref name="bar"/>.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::cp_async_bulk</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::cp_async_bulk")]
    public static unsafe void cp_async_bulk<TSpaceDst, TSpaceSrc>(TSpaceDst dstSpace, TSpaceSrc srcSpace, void* destination, void* source, uint bytes, ref ulong bar)
        where TSpaceDst : struct
        where TSpaceSrc : struct
    {
        _ = dstSpace;
        _ = srcSpace;
        ValidateLinearBulk(destination, source, bytes);
        if (bytes > 0)
        {
            Buffer.MemoryCopy(source, destination, (ulong)bytes, (ulong)bytes);
        }

        BlockBarriers.Current.CompleteTx(ref AtomicBits.As<ulong, __mbarrier_t>(ref bar), bytes);
    }

    /// <summary>Copies a tensor tile from global to shared memory via <c>cuda::ptx::cp_async_bulk_tensor</c> and reports bytes on <paramref name="bar"/>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled copy with OOB fill, interleave, and swizzle.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::cp_async_bulk_tensor</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::cp_async_bulk_tensor")]
    public static unsafe void cp_async_bulk_tensor<TSpaceDst, TSpaceSrc>(
        TSpaceDst dstSpace,
        TSpaceSrc srcSpace,
        void* destination,
        CUtensorMap* tensor_map,
        ReadOnlySpan<int> coordinates,
        ref ulong bar)
        where TSpaceDst : struct
        where TSpaceSrc : struct
    {
        _ = dstSpace;
        _ = srcSpace;
        BulkLoad(destination, tensor_map, coordinates, ref AtomicBits.As<ulong, __mbarrier_t>(ref bar));
    }

    /// <summary>Copies a tensor tile from shared to global memory via <c>cuda::ptx::cp_async_bulk_tensor</c>.</summary>
    /// <remarks>
    /// <para>Result: exact tiled store; skips out-of-bounds elements and rejects negative first coordinate.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::cp_async_bulk_tensor</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::cp_async_bulk_tensor")]
    public static unsafe void cp_async_bulk_tensor<TSpaceDst, TSpaceSrc>(
        TSpaceDst dstSpace,
        TSpaceSrc srcSpace,
        CUtensorMap* tensor_map,
        ReadOnlySpan<int> coordinates,
        void* source)
        where TSpaceDst : struct
        where TSpaceSrc : struct
    {
        _ = dstSpace;
        _ = srcSpace;
        TensorMapOps.CopySharedToGlobal(tensor_map, coordinates, source);
    }

    /// <summary>Copies a 128-byte tensor map from shared to global memory and releases it to the tensormap proxy.</summary>
    /// <remarks>
    /// <para>Result: exact 128-byte copy with full processor memory fence.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::ptx::tensormap_cp_fenceproxy</c>; PTX ISA 9.5.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_cp_fenceproxy")]
    public static unsafe void tensormap_cp_fenceproxy<TSem, TScope>(TSem sem, TScope scope, CUtensorMap* destination, CUtensorMap* source, [CudaTemplateArgument] int bytes)
        where TSem : struct
        where TScope : struct
    {
        _ = sem;
        _ = scope;
        if (bytes != TensorMapByteSize)
        {
            throw new ArgumentException($"CUtensorMap copy size must be {TensorMapByteSize} bytes, got {bytes}.", nameof(bytes));
        }

        // UGG override: UGG7001
        // Why: CUtensorMap (.b1024) has a fixed architectural size of 128 bytes per CUDA Driver API and PTX ISA 9.5.
        Buffer.MemoryCopy(source, destination, TensorMapByteSize, TensorMapByteSize);
        Interlocked.MemoryBarrier();
    }

    /// <summary>The same call as <see cref="tensormap_cp_fenceproxy"/>; the CUDA Programming Guide uses both names.</summary>
    /// <remarks>
    /// <para>Result: exact 128-byte copy with full processor memory fence.</para>
    /// <para>Source: CUDA Programming Guide, "Asynchronous Copies", tensor maps.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_copy_fenceproxy")]
    public static unsafe void tensormap_copy_fenceproxy<TSem, TScope>(TSem sem, TScope scope, CUtensorMap* destination, CUtensorMap* source, [CudaTemplateArgument] int bytes)
        where TSem : struct
        where TScope : struct =>
        tensormap_cp_fenceproxy(sem, scope, destination, source, bytes);

    /// <summary>Replaces the global base address field of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.global_address</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_global_address")]
    public static unsafe void tensormap_replace_global_address<TSpace>(TSpace space, CUtensorMap* tensor_map, void* new_val)
        where TSpace : struct
    {
        _ = space;
        tensor_map->GlobalAddress = (ulong)new_val;
    }

    /// <summary>Replaces the tensor rank field of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact; <paramref name="new_val"/> is the rank minus one, 0..4 for ranks 1..5.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.rank</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_rank")]
    public static unsafe void tensormap_replace_rank<TSpace>(TSpace space, CUtensorMap* tensor_map, uint new_val)
        where TSpace : struct
    {
        _ = space;
        // UGG override: UGG7001
        // Why: PTX ISA tensormap.replace takes the zero-based rank 0..4.
        if (new_val > 4)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "The zero-based tensor rank must be in 0..4.");
        }

        tensor_map->Rank = (byte)(new_val + 1);
    }

    /// <summary>Replaces the box dimension field at ordinal <paramref name="ord"/> of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.box_dim</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_box_dim")]
    public static unsafe void tensormap_replace_box_dim<TSpace>(TSpace space, CUtensorMap* tensor_map, uint ord, uint new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Box dimension must be at least 1.");
        }

        tensor_map->SetBoxDim(ord, new_val);
    }

    /// <summary>Replaces the global dimension field at ordinal <paramref name="ord"/> of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.global_dim</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_global_dim")]
    public static unsafe void tensormap_replace_global_dim<TSpace>(TSpace space, CUtensorMap* tensor_map, uint ord, uint new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Global dimension must be at least 1.");
        }

        tensor_map->SetGlobalDim(ord, new_val);
    }

    /// <summary>Replaces the global byte stride field at ordinal <paramref name="ord"/> of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.global_stride</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_global_stride")]
    public static unsafe void tensormap_replace_global_stride<TSpace>(TSpace space, CUtensorMap* tensor_map, uint ord, ulong new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val == 0 || (new_val % 16) != 0)
        {
            throw new ArgumentException($"global_stride must be a positive multiple of 16 bytes, got {new_val}.", nameof(new_val));
        }

        tensor_map->SetGlobalStride(ord, new_val);
    }

    /// <summary>Replaces the element stride field (<c>.tile.element_stride</c>) at ordinal <paramref name="ord"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (updates <c>.tile.element_stride</c>).</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.element_stride</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_element_stride")]
    public static unsafe void tensormap_replace_element_stride<TSpace>(TSpace space, CUtensorMap* tensor_map, uint ord, uint new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Element stride must be at least 1.");
        }

        tensor_map->SetElementStride(ord, new_val);
    }

    /// <summary>Replaces the element stride field (<c>.tile.element_stride</c>) via the <c>element_size</c> name.</summary>
    /// <remarks>
    /// <para>Result: exact (updates <c>.tile.element_stride</c> identically to <see cref="tensormap_replace_element_stride{TSpace}"/>).</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.element_stride</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_element_size")]
    public static unsafe void tensormap_replace_element_size<TSpace>(TSpace space, CUtensorMap* tensor_map, uint ord, uint new_val)
        where TSpace : struct =>
        tensormap_replace_element_stride(space, tensor_map, ord, new_val);

    /// <summary>Replaces the element data type field of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact; 0..15 are PTX's element types u8 to b6x16_p32, not <c>CUtensorMapDataType</c> values.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.elemtype</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_elemtype")]
    public static unsafe void tensormap_replace_elemtype<TSpace>(TSpace space, CUtensorMap* tensor_map, uint new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val >= PtxElementTypes.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Invalid tensor element type.");
        }

        tensor_map->DataType = (byte)PtxElementTypes[(int)new_val];
    }

    /// <summary>Replaces the out-of-bounds fill mode field of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact; 0 fills with zero, 1 with NaN.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.fill_mode</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_fill_mode")]
    public static unsafe void tensormap_replace_fill_mode<TSpace>(TSpace space, CUtensorMap* tensor_map, uint new_val)
        where TSpace : struct
    {
        _ = space;
        var fill = (CUtensorMapFloatOOBfill)new_val;
        if (!Enum.IsDefined(fill))
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Invalid out-of-bounds fill mode.");
        }

        tensor_map->OobFill = (byte)new_val;
    }

    /// <summary>Replaces the interleave layout field of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact; 0 is no interleave, 1 is 16B, 2 is 32B.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.interleave_layout</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_interleave_layout")]
    public static unsafe void tensormap_replace_interleave_layout<TSpace>(TSpace space, CUtensorMap* tensor_map, uint new_val)
        where TSpace : struct
    {
        _ = space;
        var interleave = (CUtensorMapInterleave)new_val;
        if (!Enum.IsDefined(interleave))
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Invalid interleave layout.");
        }

        tensor_map->Interleave = (byte)new_val;
    }

    /// <summary>Replaces the swizzle mode field of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact; 0 is none, 1 is 32B, 2 is 64B, 3 is 128B, 4 is 96B.</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.swizzle_mode</c>.</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_swizzle_mode")]
    public static unsafe void tensormap_replace_swizzle_mode<TSpace>(TSpace space, CUtensorMap* tensor_map, uint new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val > TensorMapOps.Swizzle96B)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Invalid swizzle mode.");
        }

        tensor_map->Swizzle = (byte)new_val;
    }

    /// <summary>Replaces the swizzle atomicity field (PTX 8.6 / SM_100+, 11th field) of a tiled tensor map.</summary>
    /// <remarks>
    /// <para>Result: exact (0 = 16B, 1 = 32B, 2 = 32B with 8B flip, 3 = 64B).</para>
    /// <para>Source: PTX ISA 9.5, <c>tensormap.replace.tile.swizzle_atomicity</c> (PTX 8.6 / SM_100+).</para>
    /// </remarks>
    [CudaName("cuda::ptx::tensormap_replace_swizzle_atomicity")]
    public static unsafe void tensormap_replace_swizzle_atomicity<TSpace>(TSpace space, CUtensorMap* tensor_map, uint new_val)
        where TSpace : struct
    {
        _ = space;
        if (new_val > TensorMapOps.Atomicity64B)
        {
            throw new ArgumentOutOfRangeException(nameof(new_val), new_val, "Swizzle atomicity must be 0, 1, 2, or 3.");
        }

        tensor_map->SwizzleAtomicity = (byte)new_val;
    }

    // PTX's .elemtype values, indexed by new_val; they differ from the driver API's CUtensorMapDataType values.
    private static readonly CUtensorMapDataType[] PtxElementTypes =
    [
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT64,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
    ];

    private static unsafe void BulkLoad(void* destination, CUtensorMap* tensorMap, ReadOnlySpan<int> coordinates, ref __mbarrier_t bar)
    {
        var bytes = TensorMapOps.CopyGlobalToShared(destination, tensorMap, coordinates);
        BlockBarriers.Current.CompleteTx(ref bar, bytes);
    }

    private static unsafe void ValidateLinearBulk(void* destination, void* source, uint bytes)
    {
        const nuint Align16 = 16;
        if (((nuint)destination % Align16) != 0 || ((nuint)source % Align16) != 0 || ((nuint)bytes % Align16) != 0)
        {
            throw new ArgumentException("cp_async_bulk requires 16-byte aligned pointers and a byte count divisible by 16.", nameof(bytes));
        }
    }
}
