using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Parameter block describing a three-dimensional copy for <see cref="CudaCalls.cudaMemcpy3D"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>cudaMemcpy3DParms</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaMemcpy3DParms</c>.</para>
/// </remarks>
[CudaName("cudaMemcpy3DParms")]
[StructLayout(LayoutKind.Sequential)]
public struct cudaMemcpy3DParms : IEquatable<cudaMemcpy3DParms>
{
    /// <summary>Source CUDA array, or <see langword="default"/> when copying from <see cref="srcPtr"/>.</summary>
    public cudaArray_t srcArray;

    /// <summary>Starting offset within the source.</summary>
    public cudaPos srcPos;

    /// <summary>Source pitched pointer, or <see langword="default"/> when copying from <see cref="srcArray"/>.</summary>
    public cudaPitchedPtr srcPtr;

    /// <summary>Destination CUDA array, or <see langword="default"/> when copying to <see cref="dstPtr"/>.</summary>
    public cudaArray_t dstArray;

    /// <summary>Starting offset within the destination.</summary>
    public cudaPos dstPos;

    /// <summary>Destination pitched pointer, or <see langword="default"/> when copying to <see cref="dstArray"/>.</summary>
    public cudaPitchedPtr dstPtr;

    /// <summary>Extent of the region to copy.</summary>
    public cudaExtent extent;

    /// <summary>Direction of the copy.</summary>
    public cudaMemcpyKind kind;

    /// <summary>Returns <see langword="true"/> when all fields are equal.</summary>
    public static bool operator ==(cudaMemcpy3DParms left, cudaMemcpy3DParms right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when any field differs.</summary>
    public static bool operator !=(cudaMemcpy3DParms left, cudaMemcpy3DParms right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaMemcpy3DParms other) =>
        srcArray == other.srcArray
        && srcPos == other.srcPos
        && srcPtr == other.srcPtr
        && dstArray == other.dstArray
        && dstPos == other.dstPos
        && dstPtr == other.dstPtr
        && extent == other.extent
        && kind == other.kind;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaMemcpy3DParms other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() =>
        HashCode.Combine(srcArray, srcPos, srcPtr, dstArray, dstPos, dstPtr, extent, kind);
}
