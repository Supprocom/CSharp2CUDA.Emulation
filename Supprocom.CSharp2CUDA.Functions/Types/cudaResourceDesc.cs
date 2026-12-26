using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Resource descriptor specifying the backing memory for a texture or surface object.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaResourceDesc</c> (<c>res.array.array</c>, <c>res.mipmap.mipmap</c>, <c>res.linear</c>, <c>res.pitch2D</c>).</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[CudaName("cudaResourceDesc")]
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceDesc : IEquatable<cudaResourceDesc>
{
    /// <summary>Kind of backing resource stored in <see cref="res"/>.</summary>
    public cudaResourceType resType;

    /// <summary>Resource-specific descriptor fields.</summary>
    public cudaResourceDescRes res;

    /// <summary>Returns <see langword="true"/> when both descriptors are equal.</summary>
    public static bool operator ==(cudaResourceDesc left, cudaResourceDesc right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when the descriptors differ.</summary>
    public static bool operator !=(cudaResourceDesc left, cudaResourceDesc right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaResourceDesc other) => resType == other.resType && res == other.res;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaResourceDesc other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => HashCode.Combine(resType, res);
}
