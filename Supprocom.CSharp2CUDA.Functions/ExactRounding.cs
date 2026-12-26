using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Rounds an exactly known number to float or double, as IEEE 754 defines the four rounding directions.</summary>
/// <remarks>
/// The number is (significand + t) * 2^exponent, negated when <c>negative</c> is set. t is 0 when <c>sticky</c> is
/// clear, and some value strictly between 0 and 1 when it is set. A caller that sets <c>sticky</c> passes a
/// significand of at least 54 bits (25 for float alone), so that t lies below the bit that decides the rounding.
/// An exact zero keeps the sign given by <c>negative</c>.
/// </remarks>
internal static class ExactRounding
{
    public enum Mode
    {
        NearestEven,
        TowardZero,
        Up,
        Down,
    }

    private static readonly ulong SingleInfinity = BitConverter.SingleToUInt32Bits(float.PositiveInfinity);
    private static readonly ulong DoubleInfinity = BitConverter.DoubleToUInt64Bits(double.PositiveInfinity);

    public static float ToSingle(bool negative, UInt128 significand, int exponent, bool sticky, Mode mode)
    {
        var magnitude = Round(negative, significand, exponent, sticky, mode, float.Epsilon, SingleInfinity);
        return BitConverter.UInt32BitsToSingle((uint)magnitude | (negative ? 0x80000000U : 0U));
    }

    public static double ToDouble(bool negative, UInt128 significand, int exponent, bool sticky, Mode mode)
    {
        var magnitude = Round(negative, significand, exponent, sticky, mode, double.Epsilon, DoubleInfinity);
        return BitConverter.UInt64BitsToDouble(magnitude | (negative ? 0x8000000000000000UL : 0UL));
    }

    /// <summary>Splits a finite double into its sign and |x| = significand * 2^exponent.</summary>
    public static (bool Negative, ulong Significand, int Exponent) Split(double x)
    {
        var bits = BitConverter.DoubleToUInt64Bits(x);
        var stored = Precision<double>() - 1;

        // The exponent field of infinity has every bit set, so it is also the field's mask.
        var field = (int)((bits >> stored) & (DoubleInfinity >> stored));
        var fraction = bits & ((1UL << stored) - 1);
        var smallest = Math.ILogB(double.Epsilon);
        return field == 0
            ? (double.IsNegative(x), fraction, smallest)
            : (double.IsNegative(x), fraction | (1UL << stored), smallest + field - 1);
    }

    // The number of bits of the significand, with the leading one that isn't stored.
    private static int Precision<T>()
        where T : IBinaryFloatingPointIeee754<T> =>
        T.Pi.GetSignificandBitLength();

    // The bit pattern, without the sign, of the rounded magnitude in the format with the given precision.
    private static ulong Round<T>(
        bool negative, UInt128 significand, int exponent, bool sticky, Mode mode, T smallest, ulong infinity)
        where T : IBinaryFloatingPointIeee754<T>
    {
        if (significand == 0 && !sticky)
        {
            return 0;
        }

        // The exponent of the last bit the result keeps; denormals stop it at the format's smallest number.
        var precision = Precision<T>();
        var minimum = T.ILogB(smallest);
        var length = (Unsafe.SizeOf<UInt128>() * 8) - (int)UInt128.LeadingZeroCount(significand);
        var quantum = Math.Max(exponent + length - precision, minimum);
        var shift = quantum - exponent;

        ulong kept;
        bool half;
        bool rest;
        if (shift <= 0)
        {
            (kept, half, rest) = ((ulong)(significand << -shift), false, sticky);
        }
        else if (shift <= Unsafe.SizeOf<UInt128>() * 8)
        {
            var guard = significand >> (shift - 1);
            kept = (ulong)(guard >> 1);
            half = ((ulong)guard & 1) != 0;
            rest = sticky || (significand & ((UInt128.One << (shift - 1)) - 1)) != 0;
        }
        else
        {
            (kept, half, rest) = (0, false, true);
        }

        var away = mode switch
        {
            Mode.NearestEven => half && (rest || (kept & 1) != 0),
            Mode.Up => !negative && (half || rest),
            Mode.Down => negative && (half || rest),
            _ => false,
        };
        if (away)
        {
            kept++;
        }

        // The leading bit of a normal result adds one to the exponent field, and so does a carry out of rounding.
        var field = (ulong)(quantum - minimum);
        if (field < infinity >> (precision - 1))
        {
            var bits = (field << (precision - 1)) + kept;
            if (bits < infinity)
            {
                return bits;
            }
        }

        var toInfinity = mode == Mode.NearestEven || mode == (negative ? Mode.Down : Mode.Up);
        return toInfinity ? infinity : infinity - 1;
    }
}
