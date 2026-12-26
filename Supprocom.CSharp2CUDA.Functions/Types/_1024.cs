namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Compile-time CUDA Tile dimension marker representing <c>1024</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels".</para>
/// </remarks>
[CudaName("1024")]
public readonly record struct _1024 : IDim
{
    int IDim.Value => 1024;
}
