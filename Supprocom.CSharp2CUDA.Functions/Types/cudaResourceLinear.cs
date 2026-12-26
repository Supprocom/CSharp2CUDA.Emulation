using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Linear memory arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaResourceDesc::res.linear</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct cudaResourceLinear : IEquatable<cudaResourceLinear>
{
    /// <summary>Pointer to linear device memory.</summary>
    public void* devPtr;

    /// <summary>Channel format description of each element.</summary>
    public cudaChannelFormatDesc desc;

    /// <summary>Size of the linear memory buffer in bytes.</summary>
    public nuint sizeInBytes;

    /// <summary>Returns <see langword="true"/> when all fields are equal.</summary>
    public static bool operator ==(cudaResourceLinear left, cudaResourceLinear right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when any field differs.</summary>
    public static bool operator !=(cudaResourceLinear left, cudaResourceLinear right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaResourceLinear other) =>
        devPtr == other.devPtr && desc == other.desc && sizeInBytes == other.sizeInBytes;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaResourceLinear other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => HashCode.Combine((nuint)devPtr, desc, sizeInBytes);
}
