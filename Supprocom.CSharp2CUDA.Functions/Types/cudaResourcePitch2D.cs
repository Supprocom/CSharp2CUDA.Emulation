using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Pitched 2D memory arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaResourceDesc::res.pitch2D</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct cudaResourcePitch2D : IEquatable<cudaResourcePitch2D>
{
    /// <summary>Pointer to pitched 2D memory.</summary>
    public void* devPtr;

    /// <summary>Channel format description of each element.</summary>
    public cudaChannelFormatDesc desc;

    /// <summary>Width of the 2D region in elements.</summary>
    public nuint width;

    /// <summary>Height of the 2D region in rows.</summary>
    public nuint height;

    /// <summary>Row pitch in bytes.</summary>
    public nuint pitchInBytes;

    /// <summary>Returns <see langword="true"/> when all fields are equal.</summary>
    public static bool operator ==(cudaResourcePitch2D left, cudaResourcePitch2D right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when any field differs.</summary>
    public static bool operator !=(cudaResourcePitch2D left, cudaResourcePitch2D right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaResourcePitch2D other) =>
        devPtr == other.devPtr
        && desc == other.desc
        && width == other.width
        && height == other.height
        && pitchInBytes == other.pitchInBytes;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaResourcePitch2D other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => HashCode.Combine((nuint)devPtr, desc, width, height, pitchInBytes);
}
