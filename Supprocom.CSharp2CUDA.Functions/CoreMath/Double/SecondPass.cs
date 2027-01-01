using Supprocom.CSharp2CUDA.Functions.CoreMath.Single;
using static Supprocom.CSharp2CUDA.Functions.CoreMath.Double.Dint64;

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// The kernels of the second pass, on Dint64. Their relative error is below 2^-104 (the Python imitation of these
// operations finds at most 2^-112); TryRound leaves 2^-100.
internal static class SecondPass
{
    // UGG override: UGG7001
    // Why: the series lengths the error bound needs, and how far Small shrinks its argument for them.
    private const int
        SmallDegree = 12,
        Halvings = 6,
        ArtanhTerms = 8,
        SineTerms = 14,
        CosineTerms = 15;

    // UGG override: UGG7001
    // Why: below 2^-6 the series of log1p is used; below 2^-30 two terms of atan's series are enough.
    private const int
        SeriesExponent = -6,
        SmallAngleExponent = -30;

    // UGG override: UGG7001
    // Why: the largest double below pi/4, up to which nothing has to be reduced.
    private const double QuarterPi = 0.7853981633974483;

    // UGG override: UGG7001
    // Why: 320 bits of 2/pi leave 128 correct bits next to any multiple of pi/2; the product with 53 bits has six words.
    private const int
        ReductionWords = 5,
        ProductWords = 7;

    // UGG override: UGG7001
    // Why: these are the mathematical constants to 128 bits.
    internal static readonly Dint64
        Ln2 = new(new UInt128(0xb17217f7d1cf79abUL, 0xc9e3b39803f2f6afUL), -1, 0),
        Ln10 = new(new UInt128(0x935d8dddaaa8ac16UL, 0xea56d62b82d30a29UL), 1, 0),
        Pi = new(new UInt128(0xc90fdaa22168c234UL, 0xc4c6628b80dc1cd1UL), 1, 0),
        HalfPi = Pi.Scale(-1);

    private static readonly double Ln2AsDouble = Ln2.ToDouble();

    private static readonly Dint64 One = FromDouble(1.0);

    // 1/n!, and 1/(2k+1).
    private static readonly Dint64[]
        InverseFactorials = Factorials((2 * CosineTerms) - 1),
        InverseOdds = Odds(ArtanhTerms);

    // e^x, for |x| < 2^11.
    internal static Dint64 Exp(in Dint64 x)
    {
        long k = NearestMultipleOfLn2(x);
        return Add(One, Small(Subtract(x, Multiply(k, Ln2)))).Scale(k);
    }

    // e^x - 1, for |x| < 2^11.
    internal static Dint64 ExpM1(in Dint64 x) =>
        NearestMultipleOfLn2(x) == 0 ? Small(x) : Subtract(Exp(x), One);

    // For x > 0.
    internal static Dint64 Log(in Dint64 x)
    {
        // x = 2^e m with m in [0.75, 1.5).
        long e = x.Exponent;
        Dint64 m = x with { Exponent = 0 };
        if (m.Mantissa >= (UInt128)3 << 126)
        {
            e++;
            m = m with { Exponent = -1 };
        }
        Dint64 difference = MinusOne(m), log;
        if (IsNearZero(difference))
        {
            log = Log1PSeries(difference);
        }
        else
        {
            var start = FromDouble(CoreMathLog.Estimate(m.ToDouble()));
            var power = Exp(start);
            log = Add(start, Divide(Subtract(m, power), Add(m, power)).Scale(1));
        }
        return Add(Multiply(e, Ln2), log);
    }

    // log(1 + x), for x > -1.
    internal static Dint64 Log1P(in Dint64 x) => IsNearZero(x) ? Log1PSeries(x) : Log(Add(One, x));

    // For |x| <= pi/4.
    internal static (Dint64 Sine, Dint64 Cosine) SinCos(in Dint64 x)
    {
        var square = Multiply(x, x);
        return (Multiply(x, Alternating(square, 1, SineTerms)), Alternating(square, 0, CosineTerms));
    }

    // x = quadrant * pi/2 + reduced modulo 2 pi, with |reduced| <= pi/4, for a finite x >= 0.
    internal static (int Quadrant, Dint64 Reduced) ReduceHalfPi(double x)
    {
        if (x <= QuarterPi)
            return (0, x == 0.0 ? default : FromDouble(x));
        ulong bits = B64.Bits(x);
        ulong mantissa = (bits & (~0UL >> 12)) | (1UL << 52);
        int exponent = (int)(bits >> 52) - 1075;

        // The words of 1/(2 pi) above these only add multiples of four quadrants.
        int first = (exponent / 64) + 1;
        Span<ulong> product = stackalloc ulong[ProductWords];
        ulong carry = 0;
        for (int i = ReductionWords - 1; i >= 0; i--)
        {
            UInt128 t = ((UInt128)mantissa * CoreMathTrig.InverseTwoPiWord(first + i)) + carry;
            product[ReductionWords - 1 - i] = (ulong)t;
            carry = (ulong)(t >> 64);
        }
        product[ReductionWords] = carry;

        // x * 2/pi = product / 2^point modulo four.
        int point = (64 * (first + ReductionWords - 1)) - exponent - 2;
        int quadrant = (int)(WordAt(product, point) & 3);
        var high = new UInt128(WordAt(product, point - 64), WordAt(product, point - 128));
        ulong low = WordAt(product, point - 192);
        ulong sign = (ulong)(high >> 127);
        if (sign != 0)
        {
            quadrant++;
            low = 0 - low;
            high = ~high + (low == 0 ? 1UL : 0UL);
        }
        int zeros = (int)UInt128.LeadingZeroCount(high);
        high = (high << zeros) | ((UInt128)low >> (64 - zeros));
        return (quadrant & 3, Multiply(new Dint64(high, -1 - zeros, sign), HalfPi));
    }

    // The angle of (x, y), for x > 0 and y > 0.
    internal static Dint64 Atan2(in Dint64 y, in Dint64 x)
    {
        long top = Math.Max(y.Exponent, x.Exponent);
        double start = CoreMathAtan2f.Atan2((float)Approximate(y.Scale(-top)), (float)Approximate(x.Scale(-top)));
        if (start < Math.ScaleB(1.0, SmallAngleExponent))
        {
            var ratio = Divide(y, x);
            return Subtract(ratio, CubeThird(ratio));
        }
        var angle = FromDouble(start);
        bool swap = start > QuarterPi;
        var (sine, cosine) = SinCos(swap ? Subtract(HalfPi, angle) : angle);
        if (swap)
            (sine, cosine) = (cosine, sine);
        var tangent = Divide(
            Subtract(Multiply(y, cosine), Multiply(x, sine)),
            Add(Multiply(x, cosine), Multiply(y, sine)));
        return Add(angle, Subtract(tangent, CubeThird(tangent)));
    }

    // a / b, for b other than zero.
    internal static Dint64 Divide(in Dint64 a, in Dint64 b)
    {
        Dint64 m = b with { Exponent = 0, Sign = 0 };
        var inverse = FromDouble(1.0 / m.ToDouble());
        for (int step = 0; step < 2; step++)
            inverse = Add(inverse, Multiply(inverse, Subtract(One, Multiply(m, inverse))));
        var quotient = Multiply(a, inverse);
        return quotient with { Exponent = quotient.Exponent - b.Exponent, Sign = quotient.Sign ^ b.Sign };
    }

    // The square root of a >= 0.
    internal static Dint64 Sqrt(in Dint64 a)
    {
        if (a.Mantissa == 0)
            return a;
        long half = a.Exponent >> 1;
        var m = a.Scale(-2 * half);
        var inverse = FromDouble(1.0 / Math.Sqrt(m.ToDouble()));
        for (int step = 0; step < 2; step++)
        {
            var error = Subtract(One, Multiply(m, Multiply(inverse, inverse)));
            inverse = Add(inverse, Multiply(inverse, error).Scale(-1));
        }
        return Multiply(m, inverse).Scale(half);
    }

    // value rounded to the nearest double, ties to even; false when an error of 2^-100 could change the result.
    internal static bool TryRound(in Dint64 value, out double result)
    {
        ulong sign = value.Sign << 63;

        // Two bits of room, so that neither bound overflows.
        UInt128 m = value.Mantissa >> 2;
        if (m == 0)
        {
            result = B64.Value(sign);
            return true;
        }
        UInt128 error = m >> 100;
        ulong lower = Round(m - error, value.Exponent), upper = Round(m + error, value.Exponent);
        result = B64.Value(sign | lower);
        return lower == upper;
    }

    // The correctly rounded f(x), from this pass's value of it or, where that can't decide, from the third pass.
    internal static double Decide(in Dint64 value, Func<UInt128, bool, UInt128> function, double x) =>
        TryRound(value, out double result) ? result : ThirdPass.Of(function, x);

    // The same for atan2 and pow.
    internal static double Decide(in Dint64 value, Func<UInt128, UInt128, bool, UInt128> function, double x, double y) =>
        TryRound(value, out double result) ? result : ThirdPass.Of(function, x, y);

    // The bits of the double nearest to m * 2^(exponent - 125), for m >= 2^124.
    private static ulong Round(UInt128 m, long exponent)
    {
        long leading = exponent - 125 + (127 - (int)UInt128.LeadingZeroCount(m));
        if (leading > 1023)
            return B64.Bits(double.PositiveInfinity);
        if (leading < -1075)
            return 0;
        long quantum = Math.Max(leading - 52, -1074);
        int shift = (int)(quantum - (exponent - 125));
        ulong n = (ulong)(m >> shift);
        UInt128 rest = m & (((UInt128)1 << shift) - 1), half = (UInt128)1 << (shift - 1);
        if (rest > half || (rest == half && (n & 1) != 0))
            n++;

        // The implicit bit of n, and a carry out of it, go into the exponent field.
        return ((ulong)(quantum + 1074) << 52) + n;
    }

    // Dint64.Add rounds the smaller mantissa up, which wraps to zero when all its bits are ones.
    private static Dint64 Add(in Dint64 a, in Dint64 b) => Dint64.Add(BelowAllOnes(a), BelowAllOnes(b));

    private static Dint64 BelowAllOnes(in Dint64 a) =>
        a.Mantissa == UInt128.MaxValue ? a with { Mantissa = UInt128.MaxValue - 1 } : a;

    private static Dint64 Subtract(in Dint64 a, in Dint64 b) => Add(a, b.Negate());

    // m - 1 without rounding, for m in [0.5, 2); Dint64.Add would lose the last bit of m next to 1.
    private static Dint64 MinusOne(in Dint64 m)
    {
        UInt128 difference = m.Exponent == 0 ? m.Mantissa - One.Mantissa : UInt128.Zero - m.Mantissa;
        if (difference == 0)
            return default;
        int zeros = (int)UInt128.LeadingZeroCount(difference);
        return new Dint64(difference << zeros, m.Exponent - zeros, m.Exponent == 0 ? 0UL : 1UL);
    }

    private static bool IsNearZero(in Dint64 x) => x.Mantissa == 0 || x.Exponent < SeriesExponent;

    // x as a double for a start value; what is below the normal range counts as zero.
    private static double Approximate(in Dint64 x) => x.Mantissa == 0 || x.Exponent < -1022 ? 0.0 : x.ToDouble();

    private static long NearestMultipleOfLn2(in Dint64 x) =>
        x.Exponent < -2 ? 0 : (long)Math.Round(Approximate(x) / Ln2AsDouble);

    // e^r - 1 for |r| <= ln 2 / 2: the series at r / 2^6, then six times e^(2u) - 1 = 2(e^u - 1) + (e^u - 1)^2.
    private static Dint64 Small(in Dint64 r)
    {
        var u = r.Scale(-Halvings);
        var p = InverseFactorials[SmallDegree];
        for (int n = SmallDegree - 1; n >= 1; n--)
            p = Add(Multiply(p, u), InverseFactorials[n]);
        u = Multiply(p, u);
        for (int i = 0; i < Halvings; i++)
            u = Add(u.Scale(1), Multiply(u, u));
        return u;
    }

    // 2 artanh(z) = log(1 + x) with z = x / (2 + x).
    private static Dint64 Log1PSeries(in Dint64 x)
    {
        var z = Divide(x, Add(One.Scale(1), x));
        var square = Multiply(z, z);
        var p = InverseOdds[ArtanhTerms - 1];
        for (int k = ArtanhTerms - 2; k >= 0; k--)
            p = Add(Multiply(p, square), InverseOdds[k]);
        return Multiply(p, z).Scale(1);
    }

    // The sum over k < terms of (-square)^k / (first + 2k)!.
    private static Dint64 Alternating(in Dint64 square, int first, int terms)
    {
        var p = InverseFactorials[first + (2 * (terms - 1))];
        for (int n = first + (2 * (terms - 2)); n >= first; n -= 2)
            p = Subtract(InverseFactorials[n], Multiply(p, square));
        return p;
    }

    private static Dint64 CubeThird(in Dint64 x) => Multiply(Multiply(x, Multiply(x, x)), InverseOdds[1]);

    // The 64 bits of words, least significant first, from the bit position on.
    private static ulong WordAt(ReadOnlySpan<ulong> words, int position)
    {
        int i = position / 64, offset = position % 64;
        return offset == 0 ? words[i] : (words[i] >> offset) | (words[i + 1] << (64 - offset));
    }

    private static Dint64[] Factorials(int count)
    {
        var result = new Dint64[count];
        result[0] = One;
        for (int n = 1; n < count; n++)
            result[n] = Divide(result[n - 1], FromDouble(n));
        return result;
    }

    private static Dint64[] Odds(int count)
    {
        var result = new Dint64[count];
        for (int k = 0; k < count; k++)
            result[k] = Divide(One, FromDouble((2 * k) + 1));
        return result;
    }

    // log2, log10.
    private static readonly Dint64 InverseLn2 = Divide(One, Ln2), InverseLn10 = Divide(One, Ln10);

    internal static Dint64 Log2(in Dint64 x) => Multiply(Log(x), InverseLn2);

    internal static Dint64 Log10(in Dint64 x) => Multiply(Log(x), InverseLn10);

    // sin, cos, sincos, tan, sinpi, cospi

    // sin and cos of reduced + quadrant * pi/2, for |reduced| <= pi/4.
    private static (Dint64 Sine, Dint64 Cosine) SinCosQuadrant(int quadrant, in Dint64 reduced)
    {
        var (sine, cosine) = SinCos(reduced with { Sign = 0 });
        if (reduced.Sign != 0)
            sine = sine.Negate();
        return (quadrant & 3) switch
        {
            0 => (sine, cosine),
            1 => (cosine, sine.Negate()),
            2 => (sine.Negate(), cosine.Negate()),
            _ => (cosine.Negate(), sine),
        };
    }

    // sin, cos, sincos, tan

    // sin x and cos x, for a finite x.
    internal static (Dint64 Sine, Dint64 Cosine) SinCosOfRadians(double x)
    {
        var (quadrant, reduced) = ReduceHalfPi(Math.Abs(x));
        var (sine, cosine) = SinCosQuadrant(quadrant, reduced);
        return (x < 0.0 ? sine.Negate() : sine, cosine);
    }

    // tan

    // tan x, for a finite x other than zero; no double is a multiple of pi/2, so neither sine nor cosine is zero.
    internal static Dint64 Tan(double x)
    {
        var (sine, cosine) = SinCosOfRadians(x);
        return Divide(sine, cosine);
    }

    // sinpi, cospi

    // sin(pi x) and cos(pi x), for |x| < 2^52. What is left next to the nearest multiple of 1/2 is exact.
    internal static (Dint64 Sine, Dint64 Cosine) SinCosOfHalfTurns(double x)
    {
        double halves = Math.Round(2.0 * x), rest = x - (0.5 * halves);
        var angle = rest == 0.0 ? default : Dint64.Multiply(FromDouble(rest), Pi);
        return SinCosQuadrant((int)((long)halves & 3), angle);
    }

    // sinh, cosh, tanh.

    // (m + m / (m + 1)) / 2 with m = e^|x| - 1 and the sign of x, for 0 < |x| < 2^11.
    internal static Dint64 Sinh(in Dint64 x)
    {
        var m = ExpM1(x with { Sign = 0 });
        return Add(m, Divide(m, Add(m, One))).Scale(-1) with { Sign = x.Sign };
    }

    // For |x| < 2^11.
    internal static Dint64 Cosh(in Dint64 x) => Add(Exp(x), Exp(x.Negate())).Scale(-1);

    // m / (m + 2) with m = e^(2|x|) - 1 and the sign of x, for 0 < |x| < 2^10.
    internal static Dint64 Tanh(in Dint64 x)
    {
        var m = ExpM1(x.Scale(1) with { Sign = 0 });
        return Divide(m, Add(m, One.Scale(1))) with { Sign = x.Sign };
    }

    // asinh, acosh, atanh.

    // log1p(a + a^2 / (1 + sqrt(1 + a^2))) with a = |x| and the sign of x, for x other than zero; the exponent of a^2
    // is a long and can't overflow.
    internal static Dint64 Asinh(in Dint64 x)
    {
        var square = Multiply(x, x);
        var rest = Divide(square, Add(One, Sqrt(Add(One, square))));
        return Log1P(Add(x with { Sign = 0 }, rest)) with { Sign = x.Sign };
    }

    // log1p(t + sqrt(t (t + 2))) with t = x - 1, for x > 1; t is exact below 2^127 and within 2^-127 above.
    internal static Dint64 Acosh(in Dint64 x)
    {
        var t = Subtract(x, One);
        return Log1P(Add(t, Sqrt(Multiply(t, Add(t, One.Scale(1))))));
    }

    // log1p(2 a / (1 - a)) / 2 with a = |x| and the sign of x, for 0 < |x| < 1.
    internal static Dint64 Atanh(in Dint64 x)
    {
        var a = x with { Sign = 0 };
        return Log1P(Divide(a.Scale(1), Subtract(One, a))).Scale(-1) with { Sign = x.Sign };
    }

    // asin, acos, atan, atan2.

    // For 0 < |x| < 1.
    internal static Dint64 Asin(in Dint64 x) => Atan2(x with { Sign = 0 }, OtherLeg(x)) with { Sign = x.Sign };

    // For 0 < |x| < 1.
    internal static Dint64 Acos(in Dint64 x)
    {
        var angle = Atan2(OtherLeg(x), x with { Sign = 0 });
        return x.Sign == 0 ? angle : Subtract(Pi, angle);
    }

    // For x other than zero.
    internal static Dint64 Atan(in Dint64 x) => Atan2(x with { Sign = 0 }, One) with { Sign = x.Sign };

    // atan2(y, x), for y and x other than zero.
    internal static Dint64 QuadrantAtan2(in Dint64 y, in Dint64 x)
    {
        var angle = Atan2(y with { Sign = 0 }, x with { Sign = 0 });
        return (x.Sign == 0 ? angle : Subtract(Pi, angle)) with { Sign = y.Sign };
    }

    // sqrt((1 - x)(1 + x)). For a double |x| >= 2^-74 both factors are exact; below, their error is under 2^-126.
    private static Dint64 OtherLeg(in Dint64 x) => Sqrt(Multiply(Subtract(One, x), Add(One, x)));
}
