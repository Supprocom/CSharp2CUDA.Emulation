namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Bitwise XOR operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::bit_xor")]
public readonly record struct bit_xor<T>;
