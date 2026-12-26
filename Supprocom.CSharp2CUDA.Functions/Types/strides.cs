namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Chunk strides for a CUDA Tile <c>strided_view</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::strides</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::strides")]
public readonly struct strides : IEquatable<strides>
{
    private readonly uint[]? _values;

    /// <summary>Creates strides from the given per-axis chunk step sizes (rank 1..4).</summary>
    /// <param name="values">The stride along each axis.</param>
    /// <exception cref="ArgumentException">Thrown when fewer than 1 or more than 4 strides are supplied.</exception>
    public strides(params uint[] values)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (values.Length < 1 || values.Length > TileShape.MaxRank)
        {
            throw new ArgumentException($"strides rank must be in 1..{TileShape.MaxRank}.", nameof(values));
        }

        _values = new uint[values.Length];
        Array.Copy(values, _values, values.Length);
    }

    internal int Rank => _values?.Length ?? 0;

    internal uint this[int axis] => _values is null ? 0U : _values[axis];

    /// <summary>Returns <see langword="true"/> if both strides have the same rank and values.</summary>
    public bool Equals(strides other)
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
    public override bool Equals(object? obj) => obj is strides other && Equals(other);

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

    /// <summary>Tests two <see cref="strides"/> values for equality.</summary>
    public static bool operator ==(strides left, strides right) => left.Equals(right);

    /// <summary>Tests two <see cref="strides"/> values for inequality.</summary>
    public static bool operator !=(strides left, strides right) => !left.Equals(right);
}
