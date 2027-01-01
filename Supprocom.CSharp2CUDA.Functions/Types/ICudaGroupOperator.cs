namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>An operator of the cooperative group reductions and scans.</summary>
/// <typeparam name="T">The element type.</typeparam>
/// <remarks>
/// <para>
/// This interface exists only in C#. CUDA has only six operators, <see cref="plus{T}"/>, <see cref="less{T}"/>,
/// <see cref="greater{T}"/>, <see cref="bit_and{T}"/>, <see cref="bit_or{T}"/> and <see cref="bit_xor{T}"/>, and this
/// interface can't be implemented outside this package. Pass an operator of your own as a lambda.
/// </para>
/// </remarks>
public interface ICudaGroupOperator<T>
{
    /// <summary>The operator's mark in a collective's call name.</summary>
    internal string Symbol { get; }

    /// <summary>The atomic operation that applies a group's total.</summary>
    internal CooperativeRuntime.AtomicOpKind AtomicKind { get; }

    /// <summary>Combines two values.</summary>
    internal T Combine(T left, T right);

    /// <summary>The value an exclusive scan gives rank 0.</summary>
    internal T Identity();
}
