namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const nuint PipelineCopySize4 = 4;
    private const nuint PipelineCopySize8 = 8;
    private const nuint PipelineCopySize16 = 16;

    /// <summary>Copies <paramref name="size_and_align"/> bytes from global to shared memory with zero fill of 0.</summary>
    /// <remarks>
    /// <para>Result: exact bytes copied.</para>
    /// <para>Source: CUDA C++ Programming Guide, pipeline primitives (<c>__pipeline_memcpy_async</c>).</para>
    /// </remarks>
    [CudaName("__pipeline_memcpy_async")]
    public static unsafe void __pipeline_memcpy_async(void* dst_shared, void* src_global, nuint size_and_align) =>
        __pipeline_memcpy_async(dst_shared, src_global, size_and_align, zfill: 0);

    /// <summary>Copies <c>size_and_align - zfill</c> bytes from global to shared memory and zero-fills to <paramref name="size_and_align"/>.</summary>
    /// <remarks>
    /// <para>
    /// Copy executes eagerly at the call (CUDA leaves the pre-wait window as a race). Requires
    /// <paramref name="size_and_align"/> to be 4, 8, or 16, both pointers aligned to it, <paramref name="zfill"/>
    /// at most <paramref name="size_and_align"/>, <paramref name="dst_shared"/> in shared memory, and
    /// <paramref name="src_global"/> outside shared memory; otherwise throws <see cref="ArgumentException"/>.
    /// </para>
    /// <para>Result: exact bytes copied and zero-filled.</para>
    /// <para>Source: CUDA C++ Programming Guide, pipeline primitives (<c>__pipeline_memcpy_async</c>).</para>
    /// </remarks>
    [CudaName("__pipeline_memcpy_async")]
    public static unsafe void __pipeline_memcpy_async(void* dst_shared, void* src_global, nuint size_and_align, nuint zfill)
    {
        CudaThread.ThrowIfStopped();
        if (size_and_align != PipelineCopySize4 && size_and_align != PipelineCopySize8 && size_and_align != PipelineCopySize16)
        {
            throw new ArgumentException($"size_and_align must be 4, 8, or 16, got {size_and_align}.", nameof(size_and_align));
        }

        if (zfill > size_and_align)
        {
            throw new ArgumentException($"zfill ({zfill}) cannot exceed size_and_align ({size_and_align}).", nameof(zfill));
        }

        if (((nuint)dst_shared % size_and_align) != 0 || ((nuint)src_global % size_and_align) != 0)
        {
            throw new ArgumentException($"Both pointers must be aligned to {size_and_align} bytes.", nameof(dst_shared));
        }

        if (!SharedMemory.Contains(dst_shared))
        {
            throw new ArgumentException("dst_shared must reside in shared memory of the running launch.", nameof(dst_shared));
        }

        if (SharedMemory.Contains(src_global))
        {
            throw new ArgumentException("src_global must not reside in shared memory.", nameof(src_global));
        }

        var copyBytes = size_and_align - zfill;
        if (copyBytes > 0)
        {
            Buffer.MemoryCopy(src_global, dst_shared, (ulong)copyBytes, (ulong)copyBytes);
        }

        if (zfill > 0)
        {
            new Span<byte>((byte*)dst_shared + copyBytes, (int)zfill).Clear();
        }

        Interlocked.MemoryBarrier();
    }

    /// <summary>Commits all prior <see cref="__pipeline_memcpy_async(void*, void*, nuint)"/> calls of the calling thread as a numbered batch.</summary>
    /// <remarks>
    /// <para>Result: exact; increments the per-thread commit sequence number and issues a full memory fence.</para>
    /// <para>Source: CUDA C++ Programming Guide, pipeline primitives (<c>__pipeline_commit</c>).</para>
    /// </remarks>
    [CudaName("__pipeline_commit")]
    public static void __pipeline_commit()
    {
        var thread = CudaThread.Current;
        var threadId = (thread.Warp * ThreadBlock.WarpSize) + thread.Lane;
        BlockSyncState.For(thread.Block).IncrementPipelineCommit(threadId);
        Interlocked.MemoryBarrier();
    }

    /// <summary>Waits until all batches up to <c>L - n</c> of the calling thread have completed.</summary>
    /// <remarks>
    /// <para>Result: exact; because copies complete eagerly at issue, validates state and issues a full memory fence.</para>
    /// <para>Source: CUDA C++ Programming Guide, pipeline primitives (<c>__pipeline_wait_prior</c>).</para>
    /// </remarks>
    [CudaName("__pipeline_wait_prior")]
    public static void __pipeline_wait_prior(nuint n)
    {
        var thread = CudaThread.Current;
        var threadId = (thread.Warp * ThreadBlock.WarpSize) + thread.Lane;
        _ = BlockSyncState.For(thread.Block).GetPipelineCommitCount(threadId);
        _ = n;
        Interlocked.MemoryBarrier();
    }

    /// <summary>Binds completion of prior <see cref="__pipeline_memcpy_async(void*, void*, nuint)"/> calls to <paramref name="bar"/> with net arrival-count effect zero.</summary>
    /// <remarks>
    /// <para>
    /// Because copies complete eagerly at issue, validating the barrier and issuing a full fence produces the
    /// exact net count effect of zero (the increment and arrival cancel immediately).
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, pipeline primitives (<c>__pipeline_arrive_on</c>).</para>
    /// </remarks>
    [CudaName("__pipeline_arrive_on")]
    public static void __pipeline_arrive_on(ref __mbarrier_t bar)
    {
        BlockSyncState.For(CudaThread.Current.Block).ValidateBarrierInitialized(ref bar);
        Interlocked.MemoryBarrier();
    }

    /// <summary>Creates a thread-scope <see cref="CudaPipeline"/>.</summary>
    /// <remarks>
    /// <para>Result: exact; <c>quit()</c> returns <see langword="true"/> and timed waits ignore timeout per R4 #35.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::make_pipeline</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("cuda::make_pipeline")]
    public static CudaPipeline make_pipeline()
    {
        _ = CudaThread.Current;
        return new CudaPipeline(runtimeId: 0, pipeline_role.producer, isUnified: true);
    }

    /// <summary>Creates a unified group-scope <see cref="CudaPipeline"/> initializing both stage barriers to <c>group.size()</c>.</summary>
    /// <remarks>
    /// <para>Result: exact per R4 #35; synchronizes <paramref name="group"/> during creation.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::make_pipeline</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("cuda::make_pipeline")]
    public static CudaPipeline make_pipeline<TGroup>(TGroup group, ref CudaPipelineSharedState state)
        where TGroup : struct
    {
        var sync = BlockSyncState.For(CudaThread.Current.Block);
        var runtime = sync.GetPipelineRuntime(state._runtimeId);
        var groupSize = PipelineGroupOps.GetSize(group);
        sync.ExecuteUnderGate(() => runtime.RegisterUnified(groupSize));
        PipelineGroupOps.Sync(group);
        return new CudaPipeline(state._runtimeId, pipeline_role.producer, isUnified: true);
    }

    /// <summary>Creates a partitioned group-scope <see cref="CudaPipeline"/> with the given producer or consumer <paramref name="role"/>.</summary>
    /// <remarks>
    /// <para>Result: exact per R4 #35; synchronizes <paramref name="group"/> after role registration.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::make_pipeline</c> (R4 #35).</para>
    /// </remarks>
    [CudaName("cuda::make_pipeline")]
    public static CudaPipeline make_pipeline<TGroup>(TGroup group, ref CudaPipelineSharedState state, pipeline_role role)
        where TGroup : struct
    {
        var sync = BlockSyncState.For(CudaThread.Current.Block);
        var runtime = sync.GetPipelineRuntime(state._runtimeId);
        sync.ExecuteUnderGate(() => runtime.RegisterPartitioned(role));
        PipelineGroupOps.Sync(group);
        return new CudaPipeline(state._runtimeId, role, isUnified: false);
    }

    /// <summary>Waits until all but at most <paramref name="n"/> committed stages of <paramref name="pipeline"/> have completed.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline_consumer_wait_prior</c>.</para>
    /// </remarks>
    [CudaName("cuda::pipeline_consumer_wait_prior")]
    public static void pipeline_consumer_wait_prior(ref CudaPipeline pipeline, [CudaTemplateArgument] int n) =>
        pipeline.WaitPrior(n);

    /// <summary>Copies <paramref name="bytes"/> from <paramref name="source"/> to <paramref name="destination"/> associated with <paramref name="pipeline"/>.</summary>
    /// <remarks>
    /// <para>Result: exact bytes copied eagerly with a full memory fence.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::memcpy_async</c>.</para>
    /// </remarks>
    [CudaName("cuda::memcpy_async")]
    public static unsafe void memcpy_async(void* destination, void* source, nuint bytes, ref CudaPipeline pipeline)
    {
        CudaThread.ThrowIfStopped();
        _ = pipeline;
        if (bytes > 0)
        {
            Buffer.MemoryCopy(source, destination, (ulong)bytes, (ulong)bytes);
        }

        Interlocked.MemoryBarrier();
    }

    /// <summary>Copies <paramref name="bytes"/>.size bytes from <paramref name="source"/> to <paramref name="destination"/> associated with <paramref name="pipeline"/>.</summary>
    /// <remarks>
    /// <para>Result: exact bytes copied eagerly with a full memory fence.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::memcpy_async</c>.</para>
    /// </remarks>
    [CudaName("cuda::memcpy_async")]
    public static unsafe void memcpy_async(void* destination, void* source, aligned_size_t bytes, ref CudaPipeline pipeline) =>
        memcpy_async(destination, source, bytes.size, ref pipeline);
}
