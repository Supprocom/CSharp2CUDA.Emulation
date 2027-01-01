namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Chunk strides for a CUDA Tile <c>strided_view</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::strides</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::strides")]
public readonly struct strides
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
}
