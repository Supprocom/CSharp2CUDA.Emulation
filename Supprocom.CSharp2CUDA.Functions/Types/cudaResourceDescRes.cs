using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Container holding the resource-specific fields of <see cref="cudaResourceDesc.res"/> without union overlap.</summary>
/// <remarks>
/// <para>Result: exposes <c>array</c>, <c>mipmap</c>, <c>linear</c>, and <c>pitch2D</c> matching CUDA's field paths.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceDescRes : IEquatable<cudaResourceDescRes>
{
    /// <summary>CUDA array resource fields.</summary>
    public cudaResourceArray array;

    /// <summary>CUDA mipmapped array resource fields.</summary>
    public cudaResourceMipmap mipmap;

    /// <summary>Linear memory resource fields.</summary>
    public cudaResourceLinear linear;

    /// <summary>Pitched 2D memory resource fields.</summary>
    public cudaResourcePitch2D pitch2D;

    /// <summary>Returns <see langword="true"/> when all arms are equal.</summary>
    public static bool operator ==(cudaResourceDescRes left, cudaResourceDescRes right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when any arm differs.</summary>
    public static bool operator !=(cudaResourceDescRes left, cudaResourceDescRes right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaResourceDescRes other) =>
        array == other.array && mipmap == other.mipmap && linear == other.linear && pitch2D == other.pitch2D;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaResourceDescRes other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => HashCode.Combine(array, mipmap, linear, pitch2D);
}
