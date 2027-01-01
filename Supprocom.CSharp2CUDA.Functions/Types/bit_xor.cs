namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Bitwise XOR operator tag for cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA C++ Programming Guide, "Cooperative Groups — Collectives".</para>
/// </remarks>
[CudaName("cooperative_groups::bit_xor")]
public readonly struct bit_xor<T> : ICudaGroupOperator<T>
{
    string ICudaGroupOperator<T>.Symbol => "^";

    CooperativeRuntime.AtomicOpKind ICudaGroupOperator<T>.AtomicKind => CooperativeRuntime.AtomicOpKind.BitXor;

    T ICudaGroupOperator<T>.Combine(T left, T right) => CooperativeRuntime.BitXor(left, right);

    T ICudaGroupOperator<T>.Identity() => CooperativeRuntime.Zero<T>();
}
