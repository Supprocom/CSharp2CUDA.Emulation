namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Addition operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::plus")]
public readonly record struct plus<T>;
