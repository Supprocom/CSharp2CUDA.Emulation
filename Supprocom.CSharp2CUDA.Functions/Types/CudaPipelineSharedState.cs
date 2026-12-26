using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::pipeline_shared_state&lt;Scope, Count&gt;</c>: unmanaged handle for shared multi-stage pipeline state.</summary>
/// <remarks>
/// <para>
/// Holds an opaque identifier indexing per-block stage barrier state inside the active launch,
/// allowing storage in <c>__shared__</c> memory via <see cref="CudaCalls.shared{T}"/>.
/// </para>
/// <para>Result: exact stage-count tracking and shared-state handle semantics.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline_shared_state</c> (NVIDIA/cccl <c>c84e972e8d26758ef9917739a9d4ed78f5ac197d</c>, R4 #35).</para>
/// </remarks>
[CudaName("cuda::pipeline_shared_state")]
[StructLayout(LayoutKind.Sequential, Size = 8)]
public readonly struct CudaPipelineSharedState : IEquatable<CudaPipelineSharedState>
{
    internal readonly int _stages;
    internal readonly int _runtimeId;

    /// <summary>Creates shared state for a pipeline with <paramref name="count"/> stages.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="ArgumentOutOfRangeException"/> if <paramref name="count"/> is below 1.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline_shared_state</c>.</para>
    /// </remarks>
    public CudaPipelineSharedState([CudaTemplateArgument] int count)
    {
        if (count < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(count), count, "Pipeline stage count must be at least 1.");
        }

        _stages = count;
        _runtimeId = BlockSyncState.For(CudaThread.Current.Block).CreatePipelineRuntime(count);
    }

    /// <summary>Compares two shared-state handles for equality.</summary>
    public static bool operator ==(CudaPipelineSharedState left, CudaPipelineSharedState right) =>
        left._runtimeId == right._runtimeId && left._stages == right._stages;

    /// <summary>Compares two shared-state handles for inequality.</summary>
    public static bool operator !=(CudaPipelineSharedState left, CudaPipelineSharedState right) =>
        !(left == right);

    /// <summary>Compares this shared-state handle with another for equality.</summary>
    public bool Equals(CudaPipelineSharedState other) => this == other;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is CudaPipelineSharedState other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => HashCode.Combine(_stages, _runtimeId);
}
