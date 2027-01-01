namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Addition operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact for wrapping integer arithmetic; left-to-right rounded order for floating point.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::plus")]
public readonly struct plus<T> : ICudaGroupOperator<T>
{
    string ICudaGroupOperator<T>.Symbol => "+";

    CooperativeRuntime.AtomicOpKind ICudaGroupOperator<T>.AtomicKind => CooperativeRuntime.AtomicOpKind.Add;

    T ICudaGroupOperator<T>.Combine(T left, T right) => CooperativeRuntime.Add(left, right);

    T ICudaGroupOperator<T>.Identity() => CooperativeRuntime.Zero<T>();
}
