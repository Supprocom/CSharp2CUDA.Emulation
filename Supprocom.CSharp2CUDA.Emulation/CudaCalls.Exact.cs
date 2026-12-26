using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    private const long DoubleMantissaMask = 0x000F_FFFF_FFFF_FFFF;

    // The binary64 format of IEEE 754: the largest and smallest exponent of a normal number and, for scalbn,
    // the exponent from which down x * 2^n is below half of the smallest denormal.
    private static readonly int DoubleMaxExponent = Math.ILogB(double.MaxValue);
    private static readonly int DoubleMinExponent = 1 - DoubleMaxExponent;
    private static readonly int DoubleZeroExponent = Math.ILogB(double.Epsilon) - 2;

    /// <summary>Absolute value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("fabs")]
    public static double fabs(double x) => Math.Abs(x);

    /// <summary>x - n*y, where n is x / y with its fractional part dropped.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("fmodf")]
    public static float fmodf(float x, float y) => x % y;

    /// <summary>x - n*y, where n is x / y with its fractional part dropped.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("fmod")]
    public static double fmod(double x, double y) => x % y;

    /// <summary>x - n*y, where n is the integer nearest x / y, the even one in a tie.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("remainderf")]
    public static float remainderf(float x, float y) => remquof(x, y, out _);

    /// <summary>x - n*y, where n is the integer nearest x / y, the even one in a tie.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("remainder")]
    public static double remainder(double x, double y) => remquo(x, y, out _);

    /// <summary>The remainder as remainderf gives it, and the low part of the quotient n.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. quo gets the sign of x / y and the low 3 bits
    /// of the magnitude of n; CUDA promises no more. It leaves quo unspecified when the result is a NaN.
    /// </remarks>
    [CudaName("remquof")]
    public static float remquof(float x, float y, out int quo) => (float)remquo(x, y, out quo);

    /// <summary>The remainder as remainder gives it, and the low part of the quotient n.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. quo gets the sign of x / y and the low 3 bits
    /// of the magnitude of n; CUDA promises no more. It leaves quo unspecified when the result is a NaN.
    /// </remarks>
    [CudaName("remquo")]
    public static double remquo(double x, double y, out int quo)
    {
        var divisor = Math.Abs(y);

        // Each step is exact and takes off 4|y|, 2|y| and |y| where they fit, the low three bits of the
        // quotient. Where a multiple of |y| overflows, what is left is already below it.
        var modEight = Math.Abs(x) % (8 * divisor);
        var modFour = modEight % (4 * divisor);
        var modTwo = modFour % (2 * divisor);
        var rest = modTwo % divisor;
        var quotient = (modFour != modEight ? 4 : 0) | (modTwo != modFour ? 2 : 0) | (rest != modTwo ? 1 : 0);

        // rest + rest is exact or overflows to infinity, while divisor / 2 would round a denormal.
        if (rest + rest > divisor || (rest + rest == divisor && (quotient & 1) != 0))
        {
            rest -= divisor;
            quotient++;
        }

        quotient &= 7;
        quo = double.IsNegative(x) == double.IsNegative(y) ? quotient : -quotient;
        if (double.IsNaN(rest))
        {
            quo = 0;
        }

        return double.IsNegative(x) ? -rest : rest;
    }

    /// <summary>x * y + z, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("fma")]
    public static double fma(double x, double y, double z) => Math.FusedMultiplyAdd(x, y, z);

    /// <summary>The larger argument; a NaN counts as missing, and +0 is larger than -0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html; PTX ISA, max.
    /// </remarks>
    [CudaName("fmax")]
    public static double fmax(double x, double y) => double.MaxNumber(x, y);

    /// <summary>The smaller argument; a NaN counts as missing, and -0 is smaller than +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html; PTX ISA, min.
    /// </remarks>
    [CudaName("fmin")]
    public static double fmin(double x, double y) => double.MinNumber(x, y);

    /// <summary>The same as fmax.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("max")]
    public static double max(double a, double b) => fmax(a, b);

    /// <summary>The same as fmin.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("min")]
    public static double min(double a, double b) => fmin(a, b);

    /// <summary>x - y when x is larger than y, otherwise +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. x - y is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("fdimf")]
    public static float fdimf(float x, float y) => x <= y ? 0 : x - y;

    /// <summary>x - y when x is larger than y, otherwise +0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. x - y is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("fdim")]
    public static double fdim(double x, double y) => x <= y ? 0 : x - y;

    /// <summary>A quiet NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. The NaN's bits are not documented.
    /// </remarks>
    [CudaName("nanf")]
    public static float nanf(string tagp) => float.NaN;

    /// <summary>A quiet NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. The NaN's bits are not documented.
    /// </remarks>
    [CudaName("nan")]
    public static double nan(string tagp) => double.NaN;

    /// <summary>Square root, rounded to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html; IEEE 754 squareRoot.
    /// </remarks>
    [CudaName("sqrt")]
    public static double sqrt(double x) => Math.Sqrt(x);

    /// <summary>The smallest integer not less than x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("ceil")]
    public static double ceil(double x) => Math.Ceiling(x);

    /// <summary>The largest integer not greater than x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("floor")]
    public static double floor(double x) => Math.Floor(x);

    /// <summary>x without its fractional part.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("truncf")]
    public static float truncf(float x) => MathF.Truncate(x);

    /// <summary>x without its fractional part.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("trunc")]
    public static double trunc(double x) => Math.Truncate(x);

    /// <summary>The nearest integer, halfway cases away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("roundf")]
    public static float roundf(float x) => (float)round(x);

    /// <summary>The nearest integer, halfway cases away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("round")]
    public static double round(double x) => Math.Round(x, MidpointRounding.AwayFromZero);

    /// <summary>The nearest integer, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("nearbyintf")]
    public static float nearbyintf(float x) => MathF.Round(x, MidpointRounding.ToEven);

    /// <summary>The nearest integer, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("nearbyint")]
    public static double nearbyint(double x) => Math.Round(x, MidpointRounding.ToEven);

    /// <summary>The nearest integer, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("rintf")]
    public static float rintf(float x) => nearbyintf(x);

    /// <summary>The nearest integer, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("rint")]
    public static double rint(double x) => nearbyint(x);

    /// <summary>The nearest integer as a long long, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. CUDA leaves the result undefined when it
    /// does not fit a long long.
    /// </remarks>
    [CudaName("llrintf")]
    public static long llrintf(float x) => (long)rintf(x);

    /// <summary>The nearest integer as a long long, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. CUDA leaves the result undefined when it
    /// does not fit a long long.
    /// </remarks>
    [CudaName("llrint")]
    public static long llrint(double x) => (long)rint(x);

    /// <summary>The nearest integer as a long long, halfway cases away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. CUDA leaves the result undefined when it
    /// does not fit a long long.
    /// </remarks>
    [CudaName("llroundf")]
    public static long llroundf(float x) => (long)roundf(x);

    /// <summary>The nearest integer as a long long, halfway cases away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. CUDA leaves the result undefined when it
    /// does not fit a long long.
    /// </remarks>
    [CudaName("llround")]
    public static long llround(double x) => (long)round(x);

    /// <summary>The nearest integer as a long, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. CUDA leaves the result undefined when it
    /// does not fit a long int. Uses CLong for C's platform-sized long.
    /// </remarks>
    [CudaName("lrintf")]
    public static CLong lrintf(float x) => ToCLong(rintf(x));

    /// <summary>The nearest integer as a long, halfway cases to the even one.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. CUDA leaves the result undefined when it
    /// does not fit a long int. Uses CLong for C's platform-sized long.
    /// </remarks>
    [CudaName("lrint")]
    public static CLong lrint(double x) => ToCLong(rint(x));

    /// <summary>The nearest integer as a long, halfway cases away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. CUDA leaves the result undefined when it
    /// does not fit a long int. Uses CLong for C's platform-sized long.
    /// </remarks>
    [CudaName("lroundf")]
    public static CLong lroundf(float x) => ToCLong(roundf(x));

    /// <summary>The nearest integer as a long, halfway cases away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. CUDA leaves the result undefined when it
    /// does not fit a long int. Uses CLong for C's platform-sized long.
    /// </remarks>
    [CudaName("lround")]
    public static CLong lround(double x) => ToCLong(round(x));

    /// <summary>Splits x into m * 2^n with |m| in [0.5, 1) and returns m.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. CUDA leaves n unspecified for an infinity
    /// or a NaN.
    /// </remarks>
    [CudaName("frexpf")]
    public static float frexpf(float x, out int nptr) => (float)frexp(x, out nptr);

    /// <summary>Splits x into m * 2^n with |m| in [0.5, 1) and returns m.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. CUDA leaves n unspecified for an infinity
    /// or a NaN.
    /// </remarks>
    [CudaName("frexp")]
    public static double frexp(double x, out int nptr)
    {
        if (x == 0 || !double.IsFinite(x))
        {
            nptr = 0;
            return x;
        }

        var (significand, exponent) = Split(x);
        nptr = exponent + 1;
        return WithExponent(significand, -1);
    }

    /// <summary>x * 2^exp, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("ldexpf")]
    public static float ldexpf(float x, int exp) => scalbnf(x, exp);

    /// <summary>x * 2^exp, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("ldexp")]
    public static double ldexp(double x, int exp) => scalbn(x, exp);

    /// <summary>x * 2^n, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("scalbnf")]
    public static float scalbnf(float x, int n) => (float)scalbn(x, n);

    /// <summary>x * 2^n, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("scalbn")]
    public static double scalbn(double x, int n)
    {
        if (x == 0 || !double.IsFinite(x))
        {
            return x;
        }

        var (significand, exponent) = Split(x);
        var scaled = (long)exponent + n;
        if (scaled > DoubleMaxExponent)
        {
            return Math.CopySign(double.PositiveInfinity, x);
        }

        if (scaled >= DoubleMinExponent)
        {
            return WithExponent(significand, (int)scaled);
        }

        // Below the normal range: one multiplication by 2^-54 does the one rounding. Everything from
        // 2^DoubleZeroExponent down gives a zero.
        return WithExponent(significand, (int)Math.Max(scaled, DoubleZeroExponent) + 54) * (1.0 / (1L << 54));
    }

    /// <summary>x * 2^n, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html. Uses CLong for C's platform-sized long.
    /// </remarks>
    [CudaName("scalblnf")]
    public static float scalblnf(float x, CLong n) => (float)scalbln(x, n);

    /// <summary>x * 2^n, rounded once, to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html. Uses CLong for C's platform-sized long.
    /// </remarks>
    [CudaName("scalbln")]
    public static double scalbln(double x, CLong n) =>
        scalbn(x, (int)Math.Clamp(n.Value, int.MinValue, int.MaxValue));

    /// <summary>Splits x into a fraction, returned, and an integral part, both with the sign of x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("modff")]
    public static float modff(float x, out float iptr)
    {
        var fraction = (float)modf(x, out var whole);
        iptr = (float)whole;
        return fraction;
    }

    /// <summary>Splits x into a fraction, returned, and an integral part, both with the sign of x.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("modf")]
    public static double modf(double x, out double iptr)
    {
        iptr = Math.Truncate(x);
        return Math.CopySign(double.IsInfinity(x) ? 0 : x - iptr, x);
    }

    /// <summary>The unbiased binary exponent of x as an int.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("ilogbf")]
    public static int ilogbf(float x) => ilogb(x);

    /// <summary>The unbiased binary exponent of x as an int.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("ilogb")]
    public static int ilogb(double x)
    {
        if (x == 0 || double.IsNaN(x))
        {
            return int.MinValue;
        }

        return double.IsInfinity(x) ? int.MaxValue : Split(x).Exponent;
    }

    /// <summary>The unbiased binary exponent of x as a floating-point number.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("logbf")]
    public static float logbf(float x) => (float)logb(x);

    /// <summary>The unbiased binary exponent of x as a floating-point number.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("logb")]
    public static double logb(double x)
    {
        if (x == 0)
        {
            return double.NegativeInfinity;
        }

        // An infinity gives +infinity and a NaN a NaN.
        return double.IsFinite(x) ? Split(x).Exponent : x * x;
    }

    /// <summary>The next float after x in the direction of y; y itself when the two are equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("nextafterf")]
    public static float nextafterf(float x, float y)
    {
        if (x < y)
        {
            return MathF.BitIncrement(x);
        }

        if (x > y)
        {
            return MathF.BitDecrement(x);
        }

        return x == y ? y : float.NaN;
    }

    /// <summary>The next double after x in the direction of y; y itself when the two are equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("nextafter")]
    public static double nextafter(double x, double y)
    {
        if (x < y)
        {
            return Math.BitIncrement(x);
        }

        if (x > y)
        {
            return Math.BitDecrement(x);
        }

        return x == y ? y : double.NaN;
    }

    /// <summary>The magnitude of x with the sign of y.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("copysignf")]
    public static float copysignf(float x, float y) => MathF.CopySign(x, y);

    /// <summary>The magnitude of x with the sign of y.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("copysign")]
    public static double copysign(double x, double y) => Math.CopySign(x, y);

    /// <summary>Nonzero when a is neither an infinity nor a NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("isfinite")]
    public static int isfinite(float a) => float.IsFinite(a) ? 1 : 0;

    /// <summary>Nonzero when a is neither an infinity nor a NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("isfinite")]
    public static int isfinite(double a) => double.IsFinite(a) ? 1 : 0;

    /// <summary>Nonzero when a is an infinity.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("isinf")]
    public static int isinf(float a) => float.IsInfinity(a) ? 1 : 0;

    /// <summary>Nonzero when a is an infinity.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("isinf")]
    public static int isinf(double a) => double.IsInfinity(a) ? 1 : 0;

    /// <summary>Nonzero when a is a NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("isnan")]
    public static int isnan(float a) => float.IsNaN(a) ? 1 : 0;

    /// <summary>Nonzero when a is a NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("isnan")]
    public static int isnan(double a) => double.IsNaN(a) ? 1 : 0;

    /// <summary>Nonzero when the sign bit of a is set, also for zeros, infinities and NaNs.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__SINGLE.html.
    /// </remarks>
    [CudaName("signbit")]
    public static int signbit(float a) => float.IsNegative(a) ? 1 : 0;

    /// <summary>Nonzero when the sign bit of a is set, also for zeros, infinities and NaNs.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH__DOUBLE.html.
    /// </remarks>
    [CudaName("signbit")]
    public static int signbit(double a) => double.IsNegative(a) ? 1 : 0;

    // x, finite and not zero, as (significand with magnitude in [1, 2), binary exponent), denormals included.
    private static (double Significand, int Exponent) Split(double x)
    {
        var bits = BitConverter.DoubleToInt64Bits(x);
        var mantissa = bits & DoubleMantissaMask;
        var exponent = (int)((bits & long.MaxValue) >>> 52);
        if (exponent == 0)
        {
            var shift = long.LeadingZeroCount(mantissa) - 11;
            exponent = 1 - (int)shift;
            mantissa = (mantissa << (int)shift) & DoubleMantissaMask;
        }

        var one = BitConverter.DoubleToInt64Bits(1);
        return (BitConverter.Int64BitsToDouble((bits & long.MinValue) | one | mantissa), exponent - DoubleMaxExponent);
    }

    // The significand (magnitude in [1, 2)) times 2^exponent, for exponent in [-1022, 1023].
    private static double WithExponent(double significand, int exponent) =>
        BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(significand) + ((long)exponent << 52));

    private static CLong ToCLong(double rounded) =>
        OperatingSystem.IsWindows() ? new CLong((int)rounded) : new CLong((nint)rounded);
}
