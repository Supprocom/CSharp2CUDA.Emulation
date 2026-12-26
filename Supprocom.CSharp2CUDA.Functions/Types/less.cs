namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Minimum operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact; returns the smaller operand according to <c>&lt;</c>.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::less")]
public readonly record struct less<T>;
