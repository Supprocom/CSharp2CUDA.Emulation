namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Compile-time 1D CUDA Tile shape <c>cuda::tiles::shape&lt;D0&gt;</c>.</summary>
/// <typeparam name="D0">Extent along axis 0.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
[CudaName("cuda::tiles::shape")]
public readonly record struct shape<D0> : IShape
    where D0 : struct, IDim
{
    int IShape.Rank => 1;

    int IShape.Dim0 => default(D0).Value;

    int IShape.Dim1 => 1;

    int IShape.Dim2 => 1;

    int IShape.Dim3 => 1;
}

/// <summary>Compile-time 2D CUDA Tile shape <c>cuda::tiles::shape&lt;D0, D1&gt;</c>.</summary>
/// <typeparam name="D0">Extent along axis 0.</typeparam>
/// <typeparam name="D1">Extent along axis 1.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
[CudaName("cuda::tiles::shape")]
public readonly record struct shape<D0, D1> : IShape
    where D0 : struct, IDim
    where D1 : struct, IDim
{
    int IShape.Rank => 2;

    int IShape.Dim0 => default(D0).Value;

    int IShape.Dim1 => default(D1).Value;

    int IShape.Dim2 => 1;

    int IShape.Dim3 => 1;
}

/// <summary>Compile-time 3D CUDA Tile shape <c>cuda::tiles::shape&lt;D0, D1, D2&gt;</c>.</summary>
/// <typeparam name="D0">Extent along axis 0.</typeparam>
/// <typeparam name="D1">Extent along axis 1.</typeparam>
/// <typeparam name="D2">Extent along axis 2.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
[CudaName("cuda::tiles::shape")]
public readonly record struct shape<D0, D1, D2> : IShape
    where D0 : struct, IDim
    where D1 : struct, IDim
    where D2 : struct, IDim
{
    int IShape.Rank => 3;

    int IShape.Dim0 => default(D0).Value;

    int IShape.Dim1 => default(D1).Value;

    int IShape.Dim2 => default(D2).Value;

    int IShape.Dim3 => 1;
}

/// <summary>Compile-time 4D CUDA Tile shape <c>cuda::tiles::shape&lt;D0, D1, D2, D3&gt;</c>.</summary>
/// <typeparam name="D0">Extent along axis 0.</typeparam>
/// <typeparam name="D1">Extent along axis 1.</typeparam>
/// <typeparam name="D2">Extent along axis 2.</typeparam>
/// <typeparam name="D3">Extent along axis 3.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
[CudaName("cuda::tiles::shape")]
public readonly record struct shape<D0, D1, D2, D3> : IShape
    where D0 : struct, IDim
    where D1 : struct, IDim
    where D2 : struct, IDim
    where D3 : struct, IDim
{
    int IShape.Rank => 4;

    int IShape.Dim0 => default(D0).Value;

    int IShape.Dim1 => default(D1).Value;

    int IShape.Dim2 => default(D2).Value;

    int IShape.Dim3 => default(D3).Value;
}
