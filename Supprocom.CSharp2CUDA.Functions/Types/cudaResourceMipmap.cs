using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Mipmapped array arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field name matching CUDA's <c>cudaResourceDesc::res.mipmap</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceMipmap : IEquatable<cudaResourceMipmap>
{
    /// <summary>The CUDA mipmapped array handle.</summary>
    public cudaMipmappedArray_t mipmap;

    /// <summary>Returns <see langword="true"/> when both refer to the same mipmapped array handle.</summary>
    public static bool operator ==(cudaResourceMipmap left, cudaResourceMipmap right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when the mipmapped array handles differ.</summary>
    public static bool operator !=(cudaResourceMipmap left, cudaResourceMipmap right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaResourceMipmap other) => mipmap == other.mipmap;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaResourceMipmap other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => mipmap.GetHashCode();
}
