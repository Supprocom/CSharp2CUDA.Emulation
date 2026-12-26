namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Maximum operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact; returns the larger operand according to <c>&gt;</c>.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::greater")]
public readonly record struct greater<T>;
