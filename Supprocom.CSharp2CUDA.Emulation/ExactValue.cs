using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>
/// The exact result of an operation on finite numbers, as ExactRounding takes it: (Significand + t) * 2^Exponent,
/// negated when Negative is set, where t is 0 when Sticky is clear and between 0 and 1 when it is set.
/// </summary>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct ExactValue(bool Negative, UInt128 Significand, int Exponent, bool Sticky)
{
    // UGG override: UGG7001
    // Why: the sum of two significands needs a free bit above their top one for its carry, and no significand
    // has more than 106 bits, so with the top bit at 125 nothing is lost.
    private const int
        SumTop = 125; // bit 125 of 0 to 127: where Normalized puts the top bit of each term of a sum

    private static readonly int Bits = Unsafe.SizeOf<UInt128>() * 8;

    // The top bit of a double's significand.
    private static readonly int DoubleTop = BitOperations.Log2(ExactRounding.Split(1).Significand);

    public float ToSingle(ExactRounding.Mode mode) =>
        ExactRounding.ToSingle(Negative, Significand, Exponent, Sticky, mode);

    public double ToDouble(ExactRounding.Mode mode) =>
        ExactRounding.ToDouble(Negative, Significand, Exponent, Sticky, mode);

    public static ExactValue Of(double x)
    {
        var (negative, significand, exponent) = ExactRounding.Split(x);
        return new(negative, significand, exponent, false);
    }

    public static ExactValue Product(double x, double y)
    {
        var (a, b) = (Of(x), Of(y));
        return new(a.Negative != b.Negative, a.Significand * b.Significand, a.Exponent + b.Exponent, false);
    }

    /// <summary>x / y for x and y not zero.</summary>
    public static ExactValue Quotient(double x, double y)
    {
        var (a, b) = (Of(x).Normalized(DoubleTop), Of(y).Normalized(DoubleTop));

        // Both significands have their top bit in the same place, so the quotient has at least 64 bits.
        var dividend = a.Significand << (Bits / 2);
        var quotient = dividend / b.Significand;
        var sticky = quotient * b.Significand != dividend;
        return new(a.Negative != b.Negative, quotient, a.Exponent - b.Exponent - (Bits / 2), sticky);
    }

    /// <summary>The square root of x above zero.</summary>
    public static ExactValue SquareRoot(double x)
    {
        var a = Of(x).Normalized(DoubleTop);

        // Half of the bits, plus one where that makes the exponent even.
        var shift = (Bits / 2) + (a.Exponent & 1);
        var square = a.Significand << shift;
        var root = IntegerSquareRoot(square);
        return new(false, root, (a.Exponent - shift) / 2, root * root != square);
    }

    /// <summary>1 / sqrt(x) for a float x above zero.</summary>
    public static ExactValue ReciprocalSquareRoot(double x)
    {
        var a = Of(x).Normalized(DoubleTop);

        // floor(sqrt(floor(2^power / m))) is floor(sqrt(2^power / m)). power + exponent has to be even.
        var power = Bits - 2 + (a.Exponent & 1);
        var whole = UInt128.One << power;
        var root = IntegerSquareRoot(whole / a.Significand);
        return new(false, root, -(power + a.Exponent) / 2, root * root * a.Significand != whole);
    }

    /// <summary>a + b. An exact zero from opposite signs is -0 only when rounding down (IEEE 754, 6.3).</summary>
    public static ExactValue Sum(ExactValue a, ExactValue b, ExactRounding.Mode mode)
    {
        if (a.Significand == 0 || b.Significand == 0)
        {
            if (a.Significand != 0)
            {
                return a;
            }

            if (b.Significand != 0 || a.Negative == b.Negative)
            {
                return b;
            }

            return new(mode == ExactRounding.Mode.Down, 0, 0, false);
        }

        var (larger, smaller) = (a.Normalized(SumTop), b.Normalized(SumTop));
        if (smaller.Exponent > larger.Exponent
            || (smaller.Exponent == larger.Exponent && smaller.Significand > larger.Significand))
        {
            (larger, smaller) = (smaller, larger);
        }

        var distance = larger.Exponent - smaller.Exponent;
        var aligned = distance < Bits ? smaller.Significand >> distance : 0;
        var sticky = distance >= Bits || aligned << distance != smaller.Significand;
        if (larger.Negative == smaller.Negative)
        {
            return new(larger.Negative, larger.Significand + aligned, larger.Exponent, sticky);
        }

        // larger - (aligned + t) is (larger - aligned - 1) + (1 - t).
        var difference = larger.Significand - aligned - (sticky ? UInt128.One : UInt128.Zero);
        var negative = difference == 0 && !sticky ? mode == ExactRounding.Mode.Down : larger.Negative;
        return new(negative, difference, larger.Exponent, sticky);
    }

    private static UInt128 IntegerSquareRoot(UInt128 n)
    {
        // The double root is close; one Newton step and then whole steps make it exact.
        var root = (UInt128)Math.Sqrt((double)n);
        root = (root + (n / root)) >> 1;
        while (root * root > n)
        {
            root--;
        }

        while ((root + 1) * (root + 1) <= n)
        {
            root++;
        }

        return root;
    }

    // The same number with the top bit of its significand, which isn't zero and reaches no higher, at top.
    private ExactValue Normalized(int top)
    {
        var shift = top - (Bits - 1) + (int)UInt128.LeadingZeroCount(Significand);
        return this with { Significand = Significand << shift, Exponent = Exponent - shift };
    }
}
