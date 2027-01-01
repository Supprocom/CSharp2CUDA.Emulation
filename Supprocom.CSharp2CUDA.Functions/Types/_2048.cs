namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Compile-time CUDA Tile dimension marker representing <c>2048</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels".</para>
/// </remarks>
[CudaName("2048")]
public readonly struct _2048 : IDim
{
    int IDim.Value => 2048;
}
