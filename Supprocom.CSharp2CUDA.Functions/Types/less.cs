namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Minimum operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact; returns the smaller operand according to <c>&lt;</c>.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::less")]
public readonly struct less<T> : ICudaGroupOperator<T>
{
    string ICudaGroupOperator<T>.Symbol => "<";

    CooperativeRuntime.AtomicOpKind ICudaGroupOperator<T>.AtomicKind => CooperativeRuntime.AtomicOpKind.Min;

    T ICudaGroupOperator<T>.Combine(T left, T right) => CooperativeRuntime.Min(left, right);

    T ICudaGroupOperator<T>.Identity() => CooperativeRuntime.MaxValue<T>();
}
