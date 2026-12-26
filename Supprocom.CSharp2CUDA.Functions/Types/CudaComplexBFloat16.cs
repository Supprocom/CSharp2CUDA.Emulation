using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::std::complex&lt;__nv_bfloat16&gt;</c>: two contiguous <c>__nv_bfloat16</c> parts (real then imag), 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact layout and operators; multiplication and division follow C23 Annex G.5.2 and <c>libcu++</c> (axis-aligned fast path, dividend and denominator scaling, infinity/NaN/zero recovery enabled by default).</para>
/// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>libcudacxx/include/cuda/std/__complex/complex.h</c> (Apache-2.0 WITH LLVM-exception); C23 draft N3220 Annex G.5.2; ISO C++20 [complex.numbers].</para>
/// </remarks>
[CudaName("cuda::std::complex<__nv_bfloat16>")]
[StructLayout(LayoutKind.Explicit)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public struct CudaComplexBFloat16 : IEquatable<CudaComplexBFloat16>
{
    [FieldOffset(0)]
    private BFloat16 _re;

    [FieldOffset(2)]
    private BFloat16 _im;

    [FieldOffset(0)]
    private readonly Alignment<uint> _alignment;

    /// <summary>Constructs a complex number from its real part with zero imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    public CudaComplexBFloat16(BFloat16 re)
        : this(re, default)
    {
    }

    /// <summary>Constructs a complex number from its real and imaginary parts.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    public CudaComplexBFloat16(BFloat16 re, BFloat16 im)
    {
        _alignment = default;
        _re = re;
        _im = im;
    }

    /// <summary>Returns the real part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("real")]
    public readonly BFloat16 real() => _re;

    /// <summary>Sets the real part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("real")]
    public void real(BFloat16 value) => _re = value;

    /// <summary>Returns the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("imag")]
    public readonly BFloat16 imag() => _im;

    /// <summary>Sets the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("imag")]
    public void imag(BFloat16 value) => _im = value;

    /// <summary>Converts a single-precision complex number to bfloat16, rounding each component to nearest even.</summary>
    public static explicit operator CudaComplexBFloat16(CudaComplexFloat value) =>
        StdComplexSmallFloat.BFloat16FromFloat(value);

    /// <summary>Converts a double-precision complex number to bfloat16, rounding each component to nearest even.</summary>
    public static explicit operator CudaComplexBFloat16(CudaComplexDouble value) =>
        StdComplexSmallFloat.BFloat16FromDouble(value);

    /// <summary>Converts a half-precision complex number to bfloat16, rounding each component to nearest even.</summary>
    public static explicit operator CudaComplexBFloat16(CudaComplexHalf value) =>
        new(BFloat16.FromSingle((float)value.real()), BFloat16.FromSingle((float)value.imag()));

    /// <summary>Returns the complex value unchanged.</summary>
    public static CudaComplexBFloat16 operator +(CudaComplexBFloat16 value) => value;

    /// <summary>Negates both components by flipping their sign bits.</summary>
    public static CudaComplexBFloat16 operator -(CudaComplexBFloat16 value) => new(-value._re, -value._im);

    /// <summary>Adds two complex numbers componentwise.</summary>
    public static CudaComplexBFloat16 operator +(CudaComplexBFloat16 left, CudaComplexBFloat16 right) =>
        new(left._re + right._re, left._im + right._im);

    /// <summary>Adds a real scalar to a complex number.</summary>
    public static CudaComplexBFloat16 operator +(CudaComplexBFloat16 left, BFloat16 right) =>
        new(left._re + right, left._im);

    /// <summary>Adds a complex number to a real scalar.</summary>
    public static CudaComplexBFloat16 operator +(BFloat16 left, CudaComplexBFloat16 right) =>
        new(left + right._re, right._im);

    /// <summary>Subtracts two complex numbers componentwise.</summary>
    public static CudaComplexBFloat16 operator -(CudaComplexBFloat16 left, CudaComplexBFloat16 right) =>
        new(left._re - right._re, left._im - right._im);

    /// <summary>Subtracts a real scalar from a complex number.</summary>
    public static CudaComplexBFloat16 operator -(CudaComplexBFloat16 left, BFloat16 right) =>
        new(left._re - right, left._im);

    /// <summary>Subtracts a complex number from a real scalar.</summary>
    public static CudaComplexBFloat16 operator -(BFloat16 left, CudaComplexBFloat16 right) =>
        new(left - right._re, -right._im);

    /// <summary>Multiplies two complex numbers with C23 Annex G.5.2 infinity/NaN recovery.</summary>
    public static CudaComplexBFloat16 operator *(CudaComplexBFloat16 left, CudaComplexBFloat16 right) =>
        StdComplexSmallFloat.MultiplyBFloat16(left._re, left._im, right._re, right._im);

    /// <summary>Multiplies a complex number by a real scalar componentwise.</summary>
    public static CudaComplexBFloat16 operator *(CudaComplexBFloat16 left, BFloat16 right) =>
        new(left._re * right, left._im * right);

    /// <summary>Multiplies a real scalar by a complex number componentwise.</summary>
    public static CudaComplexBFloat16 operator *(BFloat16 left, CudaComplexBFloat16 right) =>
        new(left * right._re, left * right._im);

    /// <summary>Divides two complex numbers with <c>libcu++</c> scaling, axis-aligned fast path, and C23 Annex G.5.2 recovery.</summary>
    public static CudaComplexBFloat16 operator /(CudaComplexBFloat16 left, CudaComplexBFloat16 right) =>
        StdComplexSmallFloat.DivideBFloat16(left._re, left._im, right._re, right._im);

    /// <summary>Divides a complex number by a real scalar componentwise.</summary>
    public static CudaComplexBFloat16 operator /(CudaComplexBFloat16 left, BFloat16 right) =>
        new(left._re / right, left._im / right);

    /// <summary>Divides a real scalar by a complex number using full complex division.</summary>
    public static CudaComplexBFloat16 operator /(BFloat16 left, CudaComplexBFloat16 right) =>
        StdComplexSmallFloat.DivideBFloat16(left, default, right._re, right._im);

    /// <summary>Ordered equality comparison: true when both components are equal (-0 equals +0, NaN compares false).</summary>
    public static bool operator ==(CudaComplexBFloat16 left, CudaComplexBFloat16 right) =>
        left._re == right._re && left._im == right._im;

    /// <summary>Ordered equality comparison with a real scalar (imaginary part must be zero).</summary>
    public static bool operator ==(CudaComplexBFloat16 left, BFloat16 right) =>
        left._re == right && left._im == default(BFloat16);

    /// <summary>Ordered equality comparison with a real scalar (imaginary part must be zero).</summary>
    public static bool operator ==(BFloat16 left, CudaComplexBFloat16 right) =>
        left == right._re && right._im == default(BFloat16);

    /// <summary>Inequality comparison: logical negation of <c>==</c>.</summary>
    public static bool operator !=(CudaComplexBFloat16 left, CudaComplexBFloat16 right) => !(left == right);

    /// <summary>Inequality comparison with a real scalar: logical negation of <c>==</c>.</summary>
    public static bool operator !=(CudaComplexBFloat16 left, BFloat16 right) => !(left == right);

    /// <summary>Inequality comparison with a real scalar: logical negation of <c>==</c>.</summary>
    public static bool operator !=(BFloat16 left, CudaComplexBFloat16 right) => !(left == right);

    /// <summary>Value equality following <see cref="BFloat16"/> per component: NaN equals NaN and -0 equals +0.</summary>
    public readonly bool Equals(CudaComplexBFloat16 other) => _re.Equals(other._re) && _im.Equals(other._im);

    /// <inheritdoc/>
    public override readonly bool Equals(object? obj) => obj is CudaComplexBFloat16 other && Equals(other);

    /// <inheritdoc/>
    public override readonly int GetHashCode() => HashCode.Combine(_re, _im);

    /// <inheritdoc/>
    public override readonly string ToString() => $"({_re},{_im})";
}
