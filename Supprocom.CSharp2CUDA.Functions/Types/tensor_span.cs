namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Describes a contiguous row-major multidimensional tensor over a <see cref="Memory{T}"/> buffer.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::tensor_span</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::tensor_span")]
public readonly struct tensor_span<T>
    where T : unmanaged
{
    /// <summary>Creates a tensor span over <paramref name="data"/> with logical dimensions <paramref name="extents"/>.</summary>
    /// <param name="data">Backing memory containing at least the product of <paramref name="extents"/> elements.</param>
    /// <param name="extents">Logical extents of the tensor.</param>
    public tensor_span(Memory<T> data, extents extents)
    {
        Data = data;
        Extents = extents;
    }

    internal Memory<T> Data { get; }

    internal extents Extents { get; }
}
