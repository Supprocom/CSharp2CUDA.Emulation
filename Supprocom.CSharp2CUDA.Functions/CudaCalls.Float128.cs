namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Adds two IEEE 754 binary128 values with one rounding, ties to even.</summary>
    /// <param name="x">The first operand.</param>
    /// <param name="y">The second operand.</param>
    /// <returns>The correctly rounded sum; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ULP), ties to even; <c>x + (-x) = +0</c>, <c>-0 + +0 = +0</c>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_add")]
    public static __float128 __nv_fp128_add(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Add(x.ToBits(), y.ToBits()));

    /// <summary>Subtracts two IEEE 754 binary128 values with one rounding, ties to even.</summary>
    /// <param name="x">The minuend.</param>
    /// <param name="y">The subtrahend.</param>
    /// <returns>The correctly rounded difference; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ULP), ties to even; <c>x - x = +0</c>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_sub")]
    public static __float128 __nv_fp128_sub(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Sub(x.ToBits(), y.ToBits()));

    /// <summary>Multiplies two IEEE 754 binary128 values with one rounding, ties to even.</summary>
    /// <param name="x">The first factor.</param>
    /// <param name="y">The second factor.</param>
    /// <returns>The correctly rounded product; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ULP), ties to even; <c>0 * inf</c> yields NaN.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_mul")]
    public static __float128 __nv_fp128_mul(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Mul(x.ToBits(), y.ToBits()));

    /// <summary>Divides two IEEE 754 binary128 values with one rounding, ties to even.</summary>
    /// <param name="x">The dividend.</param>
    /// <param name="y">The divisor.</param>
    /// <returns>The correctly rounded quotient; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ULP), ties to even; <c>0 / 0</c> and <c>inf / inf</c> yield NaN.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_div")]
    public static __float128 __nv_fp128_div(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Div(x.ToBits(), y.ToBits()));

    /// <summary>Computes the square root of an IEEE 754 binary128 value with one rounding, ties to even.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The correctly rounded square root; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ULP), ties to even; <c>sqrt(-0) = -0</c>, negative inputs yield NaN.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_sqrt")]
    public static __float128 __nv_fp128_sqrt(__float128 x) =>
        __float128.FromBits(Float128Operations.Sqrt(x.ToBits()));

    /// <summary>Computes <c>x * y + z</c> as a single IEEE 754 binary128 rounding, ties to even.</summary>
    /// <param name="x">The first factor.</param>
    /// <param name="y">The second factor.</param>
    /// <param name="z">The addend.</param>
    /// <returns>The fused multiply-add result; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: correctly rounded (0 ULP), single rounding with ties to even; <c>fma(-0, 1, -0) = -0</c>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_fma")]
    public static __float128 __nv_fp128_fma(__float128 x, __float128 y, __float128 z) =>
        __float128.FromBits(Float128Operations.Fma(x.ToBits(), y.ToBits(), z.ToBits()));

    /// <summary>Clears the sign bit of an IEEE 754 binary128 value.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The magnitude of <paramref name="x"/>.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); clears bit 127 only.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_fabs")]
    public static __float128 __nv_fp128_fabs(__float128 x) =>
        __float128.FromBits(Float128Operations.Fabs(x.ToBits()));

    /// <summary>Computes the exact floating-point remainder <c>x - trunc(x / y) * y</c>.</summary>
    /// <param name="x">The dividend.</param>
    /// <param name="y">The divisor.</param>
    /// <returns>The exact remainder with the sign of <paramref name="x"/>; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); zero keeps the sign of <paramref name="x"/>; <c>y = 0</c> or infinite <paramref name="x"/> yields NaN; infinite <paramref name="y"/> returns <paramref name="x"/>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); C23 / IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_fmod")]
    public static __float128 __nv_fp128_fmod(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Fmod(x.ToBits(), y.ToBits()));

    /// <summary>Computes the exact IEEE 754 remainder <c>x - n * y</c> with <c>n = rint(x / y)</c>.</summary>
    /// <param name="x">The dividend.</param>
    /// <param name="y">The divisor.</param>
    /// <returns>The exact remainder; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); ties on quotient go to even; zero keeps the sign of <paramref name="x"/>; <c>y = 0</c> or infinite <paramref name="x"/> yields NaN; infinite <paramref name="y"/> returns <paramref name="x"/>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_remainder")]
    public static __float128 __nv_fp128_remainder(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Remainder(x.ToBits(), y.ToBits()));

    /// <summary>Returns the larger of two IEEE 754 binary128 values, ignoring a single NaN operand.</summary>
    /// <param name="x">The first operand.</param>
    /// <param name="y">The second operand.</param>
    /// <returns>The maximum value; <c>+0</c> for <c>(-0, +0)</c>; which NaN comes back when both are NaN is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); CUDA docs leave signed zero tie unspecified (R1 #16): returns <c>+0</c> for <c>(-0, +0)</c> and <c>(+0, -0)</c>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_fmax")]
    public static __float128 __nv_fp128_fmax(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Fmax(x.ToBits(), y.ToBits()));

    /// <summary>Returns the smaller of two IEEE 754 binary128 values, ignoring a single NaN operand.</summary>
    /// <param name="x">The first operand.</param>
    /// <param name="y">The second operand.</param>
    /// <returns>The minimum value; <c>-0</c> for <c>(-0, +0)</c>; which NaN comes back when both are NaN is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); CUDA docs leave signed zero tie unspecified (R1 #16): returns <c>-0</c> for <c>(-0, +0)</c> and <c>(+0, -0)</c>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_fmin")]
    public static __float128 __nv_fp128_fmin(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Fmin(x.ToBits(), y.ToBits()));

    /// <summary>Computes the positive difference <c>x - y</c> when <c>x &gt; y</c>, otherwise <c>+0</c>.</summary>
    /// <param name="x">The minuend.</param>
    /// <param name="y">The subtrahend.</param>
    /// <returns>The positive difference rounded once with ties to even, or <c>+0</c>; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact / correctly rounded (0 ULP); returns NaN when either operand is NaN.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_fdim")]
    public static __float128 __nv_fp128_fdim(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Fdim(x.ToBits(), y.ToBits()));

    /// <summary>Rounds an IEEE 754 binary128 value upward toward positive infinity to an integral value.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The smallest integral value not less than <paramref name="x"/>; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); preserves the sign of zero results.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_ceil")]
    public static __float128 __nv_fp128_ceil(__float128 x) =>
        __float128.FromBits(Float128Operations.Ceil(x.ToBits()));

    /// <summary>Rounds an IEEE 754 binary128 value downward toward negative infinity to an integral value.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The largest integral value not greater than <paramref name="x"/>; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); preserves the sign of zero results.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_floor")]
    public static __float128 __nv_fp128_floor(__float128 x) =>
        __float128.FromBits(Float128Operations.Floor(x.ToBits()));

    /// <summary>Rounds an IEEE 754 binary128 value toward zero to an integral value.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The truncated integral value; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); preserves the sign of zero results.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_trunc")]
    public static __float128 __nv_fp128_trunc(__float128 x) =>
        __float128.FromBits(Float128Operations.Trunc(x.ToBits()));

    /// <summary>Rounds an IEEE 754 binary128 value to the nearest integral value, halfway cases away from zero.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The rounded integral value; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); preserves the sign of zero results.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_round")]
    public static __float128 __nv_fp128_round(__float128 x) =>
        __float128.FromBits(Float128Operations.RoundAway(x.ToBits()));

    /// <summary>Rounds an IEEE 754 binary128 value to the nearest integral value, halfway cases to even.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The rounded integral value; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); preserves the sign of zero results.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_rint")]
    public static __float128 __nv_fp128_rint(__float128 x) =>
        __float128.FromBits(Float128Operations.Rint(x.ToBits()));

    /// <summary>Returns a value with the magnitude of <paramref name="x"/> and the sign bit of <paramref name="y"/>.</summary>
    /// <param name="x">The value supplying the magnitude bits.</param>
    /// <param name="y">The value supplying the sign bit.</param>
    /// <returns><paramref name="x"/> with bit 127 replaced by bit 127 of <paramref name="y"/>.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); operates on raw sign bit including for NaN.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_copysign")]
    public static __float128 __nv_fp128_copysign(__float128 x, __float128 y) =>
        __float128.FromBits(Float128Operations.Copysign(x.ToBits(), y.ToBits()));

    /// <summary>Splits <paramref name="x"/> into a normalized fraction in <c>[0.5, 1)</c> and a power-of-two exponent.</summary>
    /// <param name="x">The input value.</param>
    /// <param name="nptr">Receives the base-2 exponent, or <c>0</c> for zero, infinity, and NaN.</param>
    /// <returns>The normalized fraction, or <paramref name="x"/> for zero, infinity, and NaN.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); handles subnormals; CUDA leaves <paramref name="nptr"/> unspecified for infinity and NaN (R1 #14): stores <c>0</c>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); C23 / IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_frexp")]
    public static __float128 __nv_fp128_frexp(__float128 x, out int nptr) =>
        __float128.FromBits(Float128Operations.Frexp(x.ToBits(), out nptr));

    /// <summary>Multiplies <paramref name="x"/> by <c>2^exp</c> with a single IEEE 754 binary128 rounding.</summary>
    /// <param name="x">The input value.</param>
    /// <param name="exp">The base-2 exponent adjustment.</param>
    /// <returns>The scaled value rounded once with ties to even; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact / correctly rounded (0 ULP); single rounding into subnormals; accepts any <see cref="int"/> exponent without wrapping.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_ldexp")]
    public static __float128 __nv_fp128_ldexp(__float128 x, int exp) =>
        __float128.FromBits(Float128Operations.Ldexp(x.ToBits(), exp));

    /// <summary>Splits <paramref name="x"/> into its integral and fractional parts, both carrying the sign of <paramref name="x"/>.</summary>
    /// <param name="x">The input value.</param>
    /// <param name="iptr">Receives the integral part.</param>
    /// <returns>The fractional part; which NaN comes back is not promised.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); infinity returns <c>±0</c> and stores the infinity in <paramref name="iptr"/>.</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); C23 / IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_modf")]
    public static __float128 __nv_fp128_modf(__float128 x, out __float128 iptr)
    {
        var frac = Float128Operations.Modf(x.ToBits(), out var intBits);
        iptr = __float128.FromBits(intBits);
        return __float128.FromBits(frac);
    }

    /// <summary>Returns the unbiased base-2 exponent of <paramref name="x"/>.</summary>
    /// <param name="x">The input value.</param>
    /// <returns>The true exponent (including for subnormals); <see cref="int.MinValue"/> for zero and NaN; <see cref="int.MaxValue"/> for infinity.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP); <c>ilogb(±0) = ilogb(NaN) = int.MinValue</c>, <c>ilogb(±inf) = int.MaxValue</c> (R1 #15).</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); C23 / IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_ilogb")]
    public static int __nv_fp128_ilogb(__float128 x) => Float128Operations.Ilogb(x.ToBits());

    /// <summary>Returns <c>1</c> if <paramref name="x"/> is NaN, and <c>0</c> otherwise.</summary>
    /// <param name="x">The input value.</param>
    /// <returns><c>1</c> for NaN; <c>0</c> for finite values and infinities.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP).</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); C23 / IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_isnan")]
    public static int __nv_fp128_isnan(__float128 x) => Float128Operations.Isnan(x.ToBits());

    /// <summary>Returns <c>1</c> if either operand is NaN, and <c>0</c> otherwise.</summary>
    /// <param name="x">The first operand.</param>
    /// <param name="y">The second operand.</param>
    /// <returns><c>1</c> if <paramref name="x"/> or <paramref name="y"/> is NaN; <c>0</c> otherwise.</returns>
    /// <remarks>
    /// <para>Result: exact (0 ULP).</para>
    /// <para>Source: CUDA Math API 13.5 (<c>&lt;device_fp128_functions.h&gt;</c>); C23 / IEEE 754-2019.</para>
    /// </remarks>
    [CudaName("__nv_fp128_isunordered")]
    public static int __nv_fp128_isunordered(__float128 x, __float128 y) =>
        Float128Operations.Isunordered(x.ToBits(), y.ToBits());
}
