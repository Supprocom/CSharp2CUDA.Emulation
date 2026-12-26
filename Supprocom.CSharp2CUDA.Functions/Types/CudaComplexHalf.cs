using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::std::complex&lt;__half&gt;</c>: two contiguous <c>__half</c> parts (real then imag), 4 bytes aligned to 4.</summary>
/// <remarks>
/// <para>Result: exact layout and operators; multiplication and division follow C23 Annex G.5.2 and <c>libcu++</c> (axis-aligned fast path, dividend and denominator scaling, infinity/NaN/zero recovery enabled by default).</para>
/// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>libcudacxx/include/cuda/std/__complex/complex.h</c> (Apache-2.0 WITH LLVM-exception); C23 draft N3220 Annex G.5.2; ISO C++20 [complex.numbers].</para>
/// </remarks>
[CudaName("cuda::std::complex<__half>")]
[StructLayout(LayoutKind.Explicit)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public struct CudaComplexHalf : IEquatable<CudaComplexHalf>
{
    [FieldOffset(0)]
    private Half _re;

    [FieldOffset(2)]
    private Half _im;

    [FieldOffset(0)]
    private readonly Alignment<uint> _alignment;

    /// <summary>Constructs a complex number from its real part with zero imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    public CudaComplexHalf(Half re)
        : this(re, Half.Zero)
    {
    }

    /// <summary>Constructs a complex number from its real and imaginary parts.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    public CudaComplexHalf(Half re, Half im)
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
    public readonly Half real() => _re;

    /// <summary>Sets the real part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("real")]
    public void real(Half value) => _re = value;

    /// <summary>Returns the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("imag")]
    public readonly Half imag() => _im;

    /// <summary>Sets the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("imag")]
    public void imag(Half value) => _im = value;

    /// <summary>Converts a single-precision complex number to half precision, rounding each component to nearest even.</summary>
    public static explicit operator CudaComplexHalf(CudaComplexFloat value) =>
        new((Half)value.real(), (Half)value.imag());

    /// <summary>Converts a double-precision complex number to half precision, rounding each component to nearest even.</summary>
    public static explicit operator CudaComplexHalf(CudaComplexDouble value) =>
        new((Half)value.real(), (Half)value.imag());

    /// <summary>Converts a bfloat16 complex number to half precision, rounding each component to nearest even.</summary>
    public static explicit operator CudaComplexHalf(CudaComplexBFloat16 value) =>
        new((Half)value.real().ToSingle(), (Half)value.imag().ToSingle());

    /// <summary>Returns the complex value unchanged.</summary>
    public static CudaComplexHalf operator +(CudaComplexHalf value) => value;

    /// <summary>Negates both components by flipping their sign bits.</summary>
    public static CudaComplexHalf operator -(CudaComplexHalf value) =>
        new(StdComplexSmallFloat.NegateHalf(value._re), StdComplexSmallFloat.NegateHalf(value._im));

    /// <summary>Adds two complex numbers componentwise.</summary>
    public static CudaComplexHalf operator +(CudaComplexHalf left, CudaComplexHalf right) =>
        new(left._re + right._re, left._im + right._im);

    /// <summary>Adds a real scalar to a complex number.</summary>
    public static CudaComplexHalf operator +(CudaComplexHalf left, Half right) =>
        new(left._re + right, left._im);

    /// <summary>Adds a complex number to a real scalar.</summary>
    public static CudaComplexHalf operator +(Half left, CudaComplexHalf right) =>
        new(left + right._re, right._im);

    /// <summary>Subtracts two complex numbers componentwise.</summary>
    public static CudaComplexHalf operator -(CudaComplexHalf left, CudaComplexHalf right) =>
        new(left._re - right._re, left._im - right._im);

    /// <summary>Subtracts a real scalar from a complex number.</summary>
    public static CudaComplexHalf operator -(CudaComplexHalf left, Half right) =>
        new(left._re - right, left._im);

    /// <summary>Subtracts a complex number from a real scalar.</summary>
    public static CudaComplexHalf operator -(Half left, CudaComplexHalf right) =>
        new(left - right._re, StdComplexSmallFloat.NegateHalf(right._im));

    /// <summary>Multiplies two complex numbers with C23 Annex G.5.2 infinity/NaN recovery.</summary>
    public static CudaComplexHalf operator *(CudaComplexHalf left, CudaComplexHalf right) =>
        StdComplexSmallFloat.MultiplyHalf(left._re, left._im, right._re, right._im);

    /// <summary>Multiplies a complex number by a real scalar componentwise.</summary>
    public static CudaComplexHalf operator *(CudaComplexHalf left, Half right) =>
        new(left._re * right, left._im * right);

    /// <summary>Multiplies a real scalar by a complex number componentwise.</summary>
    public static CudaComplexHalf operator *(Half left, CudaComplexHalf right) =>
        new(left * right._re, left * right._im);

    /// <summary>Divides two complex numbers with <c>libcu++</c> scaling, axis-aligned fast path, and C23 Annex G.5.2 recovery.</summary>
    public static CudaComplexHalf operator /(CudaComplexHalf left, CudaComplexHalf right) =>
        StdComplexSmallFloat.DivideHalf(left._re, left._im, right._re, right._im);

    /// <summary>Divides a complex number by a real scalar componentwise.</summary>
    public static CudaComplexHalf operator /(CudaComplexHalf left, Half right) =>
        new(left._re / right, left._im / right);

    /// <summary>Divides a real scalar by a complex number using full complex division.</summary>
    public static CudaComplexHalf operator /(Half left, CudaComplexHalf right) =>
        StdComplexSmallFloat.DivideHalf(left, Half.Zero, right._re, right._im);

    /// <summary>Ordered equality comparison: true when both components are equal (-0 equals +0, NaN compares false).</summary>
    public static bool operator ==(CudaComplexHalf left, CudaComplexHalf right) =>
        left._re == right._re && left._im == right._im;

    /// <summary>Ordered equality comparison with a real scalar (imaginary part must be zero).</summary>
    public static bool operator ==(CudaComplexHalf left, Half right) =>
        left._re == right && left._im == Half.Zero;

    /// <summary>Ordered equality comparison with a real scalar (imaginary part must be zero).</summary>
    public static bool operator ==(Half left, CudaComplexHalf right) =>
        left == right._re && right._im == Half.Zero;

    /// <summary>Inequality comparison: logical negation of <c>==</c>.</summary>
    public static bool operator !=(CudaComplexHalf left, CudaComplexHalf right) => !(left == right);

    /// <summary>Inequality comparison with a real scalar: logical negation of <c>==</c>.</summary>
    public static bool operator !=(CudaComplexHalf left, Half right) => !(left == right);

    /// <summary>Inequality comparison with a real scalar: logical negation of <c>==</c>.</summary>
    public static bool operator !=(Half left, CudaComplexHalf right) => !(left == right);

    /// <summary>Value equality following <see cref="Half"/> per component: NaN equals NaN and -0 equals +0.</summary>
    public readonly bool Equals(CudaComplexHalf other) => _re.Equals(other._re) && _im.Equals(other._im);

    /// <inheritdoc/>
    public override readonly bool Equals(object? obj) => obj is CudaComplexHalf other && Equals(other);

    /// <inheritdoc/>
    public override readonly int GetHashCode() => HashCode.Combine(_re, _im);

    /// <inheritdoc/>
    public override readonly string ToString() => $"({_re},{_im})";
}
