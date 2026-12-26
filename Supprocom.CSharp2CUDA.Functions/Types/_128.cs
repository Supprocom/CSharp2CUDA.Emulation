namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Compile-time CUDA Tile dimension marker representing <c>128</c>.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels".</para>
/// </remarks>
[CudaName("128")]
public readonly record struct _128 : IDim
{
    int IDim.Value => 128;
}
