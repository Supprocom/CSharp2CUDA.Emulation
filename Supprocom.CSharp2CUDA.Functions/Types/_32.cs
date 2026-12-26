namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Compile-time CUDA Tile dimension marker representing <c>32</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels".</para>
/// </remarks>
[CudaName("32")]
public readonly record struct _32 : IDim
{
    int IDim.Value => 32;
}
