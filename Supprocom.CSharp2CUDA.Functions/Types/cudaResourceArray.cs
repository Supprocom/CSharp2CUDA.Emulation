using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Array arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field name matching CUDA's <c>cudaResourceDesc::res.array</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceArray : IEquatable<cudaResourceArray>
{
    /// <summary>The CUDA array handle.</summary>
    public cudaArray_t array;

    /// <summary>Returns <see langword="true"/> when both refer to the same array handle.</summary>
    public static bool operator ==(cudaResourceArray left, cudaResourceArray right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when the array handles differ.</summary>
    public static bool operator !=(cudaResourceArray left, cudaResourceArray right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaResourceArray other) => array == other.array;

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaResourceArray other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => array.GetHashCode();
}
