using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.Tests.Special;

/// <summary>A number M * 2^E in BigInteger, cut to <see cref="Precision"/> bits after every operation.</summary>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct BigFloat
{
    private BigFloat(BigInteger m, int e, int precision)
    {
        var excess = (int)BigInteger.Abs(m).GetBitLength() - precision;
        if (excess > 0)
        {
            m = m.Sign * (BigInteger.Abs(m) >> excess);
            e += excess;
        }

        M = m;
        E = m.IsZero ? 0 : e;
        Precision = precision;
    }

    public BigInteger M { get; }

    public int E { get; }

    public int Precision { get; }

    public bool IsZero => M.IsZero;

    public int Sign => M.Sign;

    /// <summary>floor(log2 |value|); only for a value that isn't zero.</summary>
    public int Magnitude => E + (int)BigInteger.Abs(M).GetBitLength() - 1;

    public static BigFloat Of(double x, int precision)
    {
        var number = Number.Of(x);
        return new(number.Signed, number.Exponent, precision);
    }

    public static BigFloat Of(BigInteger value, int precision) => new(value, 0, precision);

    public static BigFloat operator -(BigFloat a) => new(-a.M, a.E, a.Precision);

    public static BigFloat operator +(BigFloat a, BigFloat b)
    {
        var precision = Math.Max(a.Precision, b.Precision);
        if (a.IsZero || b.IsZero)
        {
            var other = a.IsZero ? b : a;
            return new(other.M, other.E, precision);
        }

        if (a.Magnitude < b.Magnitude)
        {
            (a, b) = (b, a);
        }

        if (a.Magnitude - b.Magnitude > precision + 2)
        {
            return new(a.M, a.E, precision);
        }

        var e = Math.Min(a.E, b.E);
        return new((a.M << (a.E - e)) + (b.M << (b.E - e)), e, precision);
    }

    public static BigFloat operator -(BigFloat a, BigFloat b) => a + -b;

    public static BigFloat operator *(BigFloat a, BigFloat b) =>
        new(a.M * b.M, a.E + b.E, Math.Max(a.Precision, b.Precision));

    public static BigFloat operator *(BigFloat a, long b) => new(a.M * b, a.E, a.Precision);

    public static BigFloat operator /(BigFloat a, BigFloat b)
    {
        var precision = Math.Max(a.Precision, b.Precision);
        var shift = precision + 2 + (int)BigInteger.Abs(b.M).GetBitLength() - (int)BigInteger.Abs(a.M).GetBitLength();
        shift = Math.Max(shift, 0);
        return new((a.M << shift) / b.M, a.E - b.E - shift, precision);
    }

    public static BigFloat operator /(BigFloat a, long b) => a / Of(new BigInteger(b), a.Precision);

    public BigFloat Scale(int powerOfTwo) => new(M, E + powerOfTwo, Precision);

    public BigFloat With(int precision) => new(M, E, precision);

    public BigFloat Abs() => Sign < 0 ? -this : this;

    public BigFloat Sqrt()
    {
        if (IsZero)
        {
            return this;
        }

        var shift = (2 * Precision) - (int)M.GetBitLength();
        shift += (E - shift) & 1;
        var n = M << shift;
        var x = BigInteger.One << (int)((n.GetBitLength() + 1) / 2);
        for (var next = (x + (n / x)) >> 1; next < x; next = (x + (n / x)) >> 1)
        {
            x = next;
        }

        return new(x, (E - shift) / 2, Precision);
    }

    public double ToDouble()
    {
        if (IsZero)
        {
            return 0;
        }

        var excess = Math.Max((int)BigInteger.Abs(M).GetBitLength() - 60, 0);
        return Math.ScaleB((double)(M >> excess), E + excess);
    }

    /// <summary>
    /// The distance of a result from this value in ulps of the given format. An infinite result counts as the power of
    /// two above the largest finite number, so it's right only from where this value rounds to it.
    /// </summary>
    public double Ulps(double result, int fractionBits = 52, int smallestExponent = -1022, int largestExponent = 1023)
    {
        var exponent = IsZero ? smallestExponent : Math.Max(Magnitude, smallestExponent);
        var ulp = exponent - fractionBits;
        if (double.IsInfinity(result))
        {
            var infinity = Of(BigInteger.One, Precision).Scale(largestExponent + 1);
            return Math.Sign(result) != Sign ? double.PositiveInfinity
                : Magnitude > largestExponent ? 0
                : (infinity - Abs()).Scale(-ulp).ToDouble();
        }

        if (double.IsNaN(result))
        {
            return double.PositiveInfinity;
        }

        var difference = Of(result, Precision) - this;
        return difference.IsZero ? 0 : Math.Abs(difference.Scale(-ulp).ToDouble());
    }
}
