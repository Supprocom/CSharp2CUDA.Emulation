namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Compile-time CUDA Tile dimension marker representing <c>2</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels".</para>
/// </remarks>
[CudaName("2")]
public readonly record struct _2 : IDim
{
    int IDim.Value => 2;
}
