namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Runtime extents of a CUDA Tile <c>tensor_span</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::extents</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::extents")]
public readonly struct extents : IEquatable<extents>
{
    private readonly uint[]? _sizes;

    /// <summary>Creates extents from the given dimension sizes (rank 1..4).</summary>
    /// <param name="sizes">The extent along each axis.</param>
    /// <exception cref="ArgumentException">Thrown when fewer than 1 or more than 4 extents are supplied.</exception>
    public extents(params uint[] sizes)
    {
        ArgumentNullException.ThrowIfNull(sizes);
        if (sizes.Length < 1 || sizes.Length > TileShape.MaxRank)
        {
            throw new ArgumentException($"extents rank must be in 1..{TileShape.MaxRank}.", nameof(sizes));
        }

        _sizes = new uint[sizes.Length];
        Array.Copy(sizes, _sizes, sizes.Length);
    }

    internal int Rank => _sizes?.Length ?? 0;

    internal uint this[int axis] => _sizes is null ? 0U : _sizes[axis];

    /// <summary>Returns <see langword="true"/> if both extents have the same rank and sizes.</summary>
    public bool Equals(extents other)
    {
        if (Rank != other.Rank)
        {
            return false;
        }

        for (var i = 0; i < Rank; i++)
        {
            if (this[i] != other[i])
            {
                return false;
            }
        }

        return true;
    }

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is extents other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode()
    {
        var hash = new HashCode();
        for (var i = 0; i < Rank; i++)
        {
            hash.Add(this[i]);
        }

        return hash.ToHashCode();
    }

    /// <summary>Tests two <see cref="extents"/> values for equality.</summary>
    public static bool operator ==(extents left, extents right) => left.Equals(right);

    /// <summary>Tests two <see cref="extents"/> values for inequality.</summary>
    public static bool operator !=(extents left, extents right) => !left.Equals(right);
}
