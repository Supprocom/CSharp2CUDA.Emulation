using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    /// <summary>Tells the compiler it may assume that <paramref name="predicate"/> is true.</summary>
    /// <remarks>
    /// <para>Here this is a no-op optimization hint. In CUDA, behavior is undefined if <paramref name="predicate"/> is false at runtime and unspecified if it has side effects.</para>
    /// <para>Result: exact no-op hint when <paramref name="predicate"/> holds.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_assume")]
    public static void __builtin_assume(bool predicate)
    {
        _ = predicate;
    }

    /// <summary>Tells the Microsoft compiler it may assume that <paramref name="predicate"/> is true.</summary>
    /// <remarks>
    /// <para>Here this is a no-op optimization hint. In CUDA, behavior is undefined if <paramref name="predicate"/> is false at runtime and unspecified if it has side effects.</para>
    /// <para>Result: exact no-op hint when <paramref name="predicate"/> holds.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__assume")]
    public static void __assume(bool predicate)
    {
        _ = predicate;
    }

    /// <summary>Returns <paramref name="input"/> while hinting that it is expected to equal <paramref name="expected"/>.</summary>
    /// <remarks>
    /// <para>Here the branch-prediction hint is ignored and <paramref name="input"/> is returned unchanged.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_expect")]
    public static CLong __builtin_expect(CLong input, CLong expected)
    {
        _ = expected;
        return input;
    }

    /// <summary>Indicates that control flow must never reach this call site.</summary>
    /// <remarks>
    /// <para>In CUDA, reaching this call at runtime is undefined behavior. Here it throws <see cref="UnreachableException"/>.</para>
    /// <para>Result: throws <see cref="UnreachableException"/> when reached.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [DoesNotReturn]
    [CudaName("__builtin_unreachable")]
    public static void __builtin_unreachable() =>
        throw new UnreachableException("Control flow reached __builtin_unreachable().");

    /// <summary>Returns 1 if the expression is known to be a compile-time constant, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>A runtime library call cannot observe whether its argument was a compile-time constant, so this always returns 0. Unlike CUDA, C# evaluates <paramref name="expression"/> before the call, so any side effects occur.</para>
    /// <para>Result: always 0 (compile-time constancy is unavailable at runtime).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_constant_p")]
    public static int __builtin_constant_p<T>(T expression)
    {
        _ = expression;
        return 0;
    }

    /// <summary>Returns <paramref name="address"/> unchanged while hinting that it is aligned to at least <paramref name="align"/> bytes.</summary>
    /// <remarks>
    /// <para>Here the alignment hint is ignored and the reference is returned unchanged without verifying alignment. In CUDA, <paramref name="align"/> must be a power-of-two integer literal.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_assume_aligned")]
    public static ref T __builtin_assume_aligned<T>(ref T address, nuint align)
    {
        _ = align;
        return ref address;
    }

    /// <summary>Returns <paramref name="address"/> unchanged while hinting that the address minus <paramref name="offset"/> bytes is aligned to at least <paramref name="align"/> bytes.</summary>
    /// <remarks>
    /// <para>Here the alignment hint is ignored and the reference is returned unchanged without verifying alignment. In CUDA, <paramref name="align"/> must be a power-of-two integer literal.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_assume_aligned")]
    public static ref T __builtin_assume_aligned<T>(ref T address, nuint align, nint offset)
    {
        _ = align;
        _ = offset;
        return ref address;
    }

    /// <summary>Returns <paramref name="address"/> unchanged while hinting that it is aligned to at least <paramref name="align"/> bytes.</summary>
    /// <remarks>
    /// <para>Here the alignment hint is ignored and the pointer is returned unchanged without verifying alignment. In CUDA, <paramref name="align"/> must be a power-of-two integer literal.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_assume_aligned")]
    public static unsafe void* __builtin_assume_aligned(void* address, nuint align)
    {
        _ = align;
        return address;
    }

    /// <summary>Returns <paramref name="address"/> unchanged while hinting that the address minus <paramref name="offset"/> bytes is aligned to at least <paramref name="align"/> bytes.</summary>
    /// <remarks>
    /// <para>Here the alignment hint is ignored and the pointer is returned unchanged without verifying alignment. In CUDA, <paramref name="align"/> must be a power-of-two integer literal.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Compiler Optimization Hints".</para>
    /// </remarks>
    [CudaName("__builtin_assume_aligned")]
    public static unsafe void* __builtin_assume_aligned(void* address, nuint align, nint offset)
    {
        _ = align;
        _ = offset;
        return address;
    }
}
