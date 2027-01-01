namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Maximum operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact; returns the larger operand according to <c>&gt;</c>.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::greater")]
public readonly struct greater<T> : ICudaGroupOperator<T>
{
    string ICudaGroupOperator<T>.Symbol => ">";

    CooperativeRuntime.AtomicOpKind ICudaGroupOperator<T>.AtomicKind => CooperativeRuntime.AtomicOpKind.Max;

    T ICudaGroupOperator<T>.Combine(T left, T right) => CooperativeRuntime.Max(left, right);

    T ICudaGroupOperator<T>.Identity() => CooperativeRuntime.MinValue<T>();
}
