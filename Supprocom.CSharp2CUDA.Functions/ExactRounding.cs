using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Rounds an exactly known number to a binary format, as IEEE 754 defines the four rounding directions.</summary>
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

    public static float ToSingle(bool negative, UInt128 significand, int exponent, bool sticky, Mode mode)
    {
        var magnitude = Round(BinaryFormat.Single, negative, significand, exponent, sticky, mode);
        return BitConverter.UInt32BitsToSingle((uint)(magnitude | (negative ? BinaryFormat.Single.SignBit : 0UL)));
    }

    public static double ToDouble(bool negative, UInt128 significand, int exponent, bool sticky, Mode mode)
    {
        var magnitude = Round(BinaryFormat.Double, negative, significand, exponent, sticky, mode);
        return BitConverter.UInt64BitsToDouble(magnitude | (negative ? BinaryFormat.Double.SignBit : 0UL));
    }

    /// <summary>Splits a finite double into its sign and |x| = significand * 2^exponent.</summary>
    public static (bool Negative, ulong Significand, int Exponent) Split(double x) =>
        Split(BinaryFormat.Double, BitConverter.DoubleToUInt64Bits(x));

    /// <summary>Splits a finite float like a double; the significand has at most 24 bits.</summary>
    public static (bool Negative, ulong Significand, int Exponent) SplitSingle(float x) =>
        Split(BinaryFormat.Single, BitConverter.SingleToUInt32Bits(x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (bool Negative, ulong Significand, int Exponent) Split(in BinaryFormat format, ulong bits)
    {
        var stored = format.Precision - 1;

        // The exponent field of infinity has every bit set, so it is also the field's mask.
        var field = (int)((bits >> stored) & (format.OverflowBits >> stored));
        var fraction = bits & ((1UL << stored) - 1);
        var smallest = format.MinSubnormalExponent;
        var negative = (bits & format.SignBit) != 0;
        return field == 0
            ? (negative, fraction, smallest)
            : (negative, fraction | (1UL << stored), smallest + field - 1);
    }

    /// <summary>The bit pattern, without the sign, of the rounded magnitude in the given format.</summary>
    /// <remarks>
    /// <c>tiesAway</c> turns NearestEven into rounding ties away from zero. <c>saturate</c> gives the largest number
    /// instead of an overflow.
    /// </remarks>
    public static ulong Round(
        in BinaryFormat format, bool negative, UInt128 significand, int exponent, bool sticky, Mode mode,
        bool tiesAway = false, bool saturate = false)
    {
        if (significand == 0 && !sticky)
        {
            return 0;
        }

        // The exponent of the last bit the result keeps; denormals stop it at the format's smallest number.
        var precision = format.Precision;
        var minimum = format.MinSubnormalExponent;
        var largest = format.LargestBits;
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
            Mode.NearestEven => half && (tiesAway || rest || (kept & 1) != 0),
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
        if (field <= largest >> (precision - 1))
        {
            var bits = (field << (precision - 1)) + kept;
            if (bits <= largest)
            {
                return bits;
            }
        }

        var toInfinity = mode == Mode.NearestEven || mode == (negative ? Mode.Down : Mode.Up);
        return saturate || (format.IsIeee && !toInfinity) ? largest : format.OverflowBits;
    }
}
