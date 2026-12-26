using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::std::complex&lt;double&gt;</c>: two contiguous <c>double</c> parts (real then imag), 16 bytes aligned to 16.</summary>
/// <remarks>
/// <para>Result: exact layout and operators; multiplication and division follow C23 Annex G.5.2 and <c>libcu++</c> (axis-aligned fast path, dividend and denominator scaling, infinity/NaN/zero recovery enabled by default).</para>
/// <para>Source: NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>, <c>libcudacxx/include/cuda/std/__complex/complex.h</c> (Apache-2.0 WITH LLVM-exception); C23 draft N3220 Annex G.5.2; ISO C++20 [complex.numbers].</para>
/// </remarks>
[CudaName("cuda::std::complex<double>")]
[StructLayout(LayoutKind.Explicit)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructors and operators; adding alternate names would invent non-CUDA public members.")]
public struct CudaComplexDouble : IEquatable<CudaComplexDouble>
{
    [FieldOffset(0)]
    private double _re;

    [FieldOffset(8)]
    private double _im;

    [FieldOffset(0)]
    private readonly Alignment<Vector128<byte>> _alignment;

    /// <summary>Constructs a complex number from its real part with zero imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    public CudaComplexDouble(double re)
        : this(re, 0.0)
    {
    }

    /// <summary>Constructs a complex number from its real and imaginary parts.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members]; NVIDIA CCCL (<c>libcu++</c>) <c>c84e972</c>.</para>
    /// </remarks>
    public CudaComplexDouble(double re, double im)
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
    public readonly double real() => _re;

    /// <summary>Sets the real part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("real")]
    public void real(double value) => _re = value;

    /// <summary>Returns the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("imag")]
    public readonly double imag() => _im;

    /// <summary>Sets the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: ISO C++20 [complex.members].</para>
    /// </remarks>
    [CudaName("imag")]
    public void imag(double value) => _im = value;

    /// <summary>Widens a single-precision complex number to double precision without loss.</summary>
    public static implicit operator CudaComplexDouble(CudaComplexFloat value) =>
        new(value.real(), value.imag());

    /// <summary>Widens a half-precision complex number to double precision without loss.</summary>
    public static implicit operator CudaComplexDouble(CudaComplexHalf value) =>
        new((double)value.real(), (double)value.imag());

    /// <summary>Widens a bfloat16 complex number to double precision without loss.</summary>
    public static implicit operator CudaComplexDouble(CudaComplexBFloat16 value) =>
        new(value.real().ToSingle(), value.imag().ToSingle());

    /// <summary>Returns the complex value unchanged.</summary>
    public static CudaComplexDouble operator +(CudaComplexDouble value) => value;

    /// <summary>Negates both components by flipping their sign bits.</summary>
    public static CudaComplexDouble operator -(CudaComplexDouble value) => new(-value._re, -value._im);

    /// <summary>Adds two complex numbers componentwise.</summary>
    public static CudaComplexDouble operator +(CudaComplexDouble left, CudaComplexDouble right) =>
        new(left._re + right._re, left._im + right._im);

    /// <summary>Adds a real scalar to a complex number.</summary>
    public static CudaComplexDouble operator +(CudaComplexDouble left, double right) =>
        new(left._re + right, left._im);

    /// <summary>Adds a complex number to a real scalar.</summary>
    public static CudaComplexDouble operator +(double left, CudaComplexDouble right) =>
        new(left + right._re, right._im);

    /// <summary>Subtracts two complex numbers componentwise.</summary>
    public static CudaComplexDouble operator -(CudaComplexDouble left, CudaComplexDouble right) =>
        new(left._re - right._re, left._im - right._im);

    /// <summary>Subtracts a real scalar from a complex number.</summary>
    public static CudaComplexDouble operator -(CudaComplexDouble left, double right) =>
        new(left._re - right, left._im);

    /// <summary>Subtracts a complex number from a real scalar.</summary>
    public static CudaComplexDouble operator -(double left, CudaComplexDouble right) =>
        new(left - right._re, -right._im);

    /// <summary>Multiplies two complex numbers with C23 Annex G.5.2 infinity/NaN recovery.</summary>
    public static CudaComplexDouble operator *(CudaComplexDouble left, CudaComplexDouble right) =>
        StdComplexDouble.Multiply(left._re, left._im, right._re, right._im);

    /// <summary>Multiplies a complex number by a real scalar componentwise.</summary>
    public static CudaComplexDouble operator *(CudaComplexDouble left, double right) =>
        new(left._re * right, left._im * right);

    /// <summary>Multiplies a real scalar by a complex number componentwise.</summary>
    public static CudaComplexDouble operator *(double left, CudaComplexDouble right) =>
        new(left * right._re, left * right._im);

    /// <summary>Divides two complex numbers with <c>libcu++</c> scaling, axis-aligned fast path, and C23 Annex G.5.2 recovery.</summary>
    public static CudaComplexDouble operator /(CudaComplexDouble left, CudaComplexDouble right) =>
        StdComplexDouble.Divide(left._re, left._im, right._re, right._im);

    /// <summary>Divides a complex number by a real scalar componentwise.</summary>
    public static CudaComplexDouble operator /(CudaComplexDouble left, double right) =>
        new(left._re / right, left._im / right);

    /// <summary>Divides a real scalar by a complex number using full complex division.</summary>
    public static CudaComplexDouble operator /(double left, CudaComplexDouble right) =>
        StdComplexDouble.Divide(left, 0.0, right._re, right._im);

    /// <summary>Ordered equality comparison: true when both components are equal (-0 equals +0, NaN compares false).</summary>
    public static bool operator ==(CudaComplexDouble left, CudaComplexDouble right) =>
        left._re == right._re && left._im == right._im;

    /// <summary>Ordered equality comparison with a real scalar (imaginary part must be zero).</summary>
    public static bool operator ==(CudaComplexDouble left, double right) =>
        left._re == right && left._im == 0.0;

    /// <summary>Ordered equality comparison with a real scalar (imaginary part must be zero).</summary>
    public static bool operator ==(double left, CudaComplexDouble right) =>
        left == right._re && right._im == 0.0;

    /// <summary>Inequality comparison: logical negation of <c>==</c>.</summary>
    public static bool operator !=(CudaComplexDouble left, CudaComplexDouble right) => !(left == right);

    /// <summary>Inequality comparison with a real scalar: logical negation of <c>==</c>.</summary>
    public static bool operator !=(CudaComplexDouble left, double right) => !(left == right);

    /// <summary>Inequality comparison with a real scalar: logical negation of <c>==</c>.</summary>
    public static bool operator !=(double left, CudaComplexDouble right) => !(left == right);

    /// <summary>Value equality following <see cref="double"/> per component: NaN equals NaN and -0 equals +0.</summary>
    public readonly bool Equals(CudaComplexDouble other) => _re.Equals(other._re) && _im.Equals(other._im);

    /// <inheritdoc/>
    public override readonly bool Equals(object? obj) => obj is CudaComplexDouble other && Equals(other);

    /// <inheritdoc/>
    public override readonly int GetHashCode() => HashCode.Combine(_re, _im);

    /// <inheritdoc/>
    public override readonly string ToString() => $"({_re},{_im})";
}
