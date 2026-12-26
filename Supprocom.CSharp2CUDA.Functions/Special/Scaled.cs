using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.Special;

// A DoubleWord times 2^Exponent: a result before its one rounding, which may lie outside a double's range.
[StructLayout(LayoutKind.Auto)]
internal readonly record struct Scaled(DoubleWord Value, int Exponent)
{
    // UGG override: UGG7001
    // Why: these are the exponent limits of the IEEE 754 binary64 format.
    private const int
        ExponentBias = 1023, // bias of the exponent field
        FractionBits = 52, // stored bits of the significand
        SmallestExponent = -1022, // exponent of the smallest normal double
        BelowSubnormals = -1076, // exponent from which a value rounds to zero
        SpecialExponentField = 2047; // exponent field of infinity

    public static Scaled Of(DoubleWord value) => new(value, 0);

    // 2^n, rounded to zero below the smallest normal number and to infinity above the largest.
    public static double PowerOfTwo(int n) => BitConverter.Int64BitsToDouble(
        (long)Math.Clamp(n + ExponentBias, 0, SpecialExponentField) << FractionBits);

    // The same value with |High| in [1, 2). Zero, infinity and NaN stay as they are.
    public Scaled Normalized()
    {
        var high = Value.High;
        if (high == 0 || !double.IsFinite(high))
        {
            return this;
        }

        var shift = Math.ILogB(high);
        var rest = -shift;
        var value = Value;
        while (rest > ExponentBias)
        {
            value = value.Times(PowerOfTwo(ExponentBias));
            rest -= ExponentBias;
        }

        while (rest < SmallestExponent)
        {
            value = value.Times(PowerOfTwo(SmallestExponent));
            rest -= SmallestExponent;
        }

        return new(value.Times(PowerOfTwo(rest)), Exponent + shift);
    }

    public Scaled Times(DoubleWord factor) => new Scaled(Value * factor, Exponent).Normalized();

    // The double nearest to the value, rounded once also where the result is denormal.
    public double ToDouble()
    {
        var x = Normalized();
        var high = x.Value.High;
        if (high == 0 || !double.IsFinite(high))
        {
            return high;
        }

        var exponent = x.Exponent;
        if (exponent >= SmallestExponent)
        {
            var sum = high + x.Value.Low;
            var half = exponent / 2;
            return sum * PowerOfTwo(half) * PowerOfTwo(exponent - half);
        }

        if (exponent < BelowSubnormals)
        {
            return Math.CopySign(0, high);
        }

        // Adding the smallest normal number rounds at the spacing of the denormals.
        var smallestNormal = Math.CopySign(PowerOfTwo(SmallestExponent - exponent), high);
        var shifted = smallestNormal + high;
        var lost = high - (shifted - smallestNormal);
        var rounded = (shifted + (lost + x.Value.Low)) - smallestNormal;
        var first = exponent / 2;
        return Math.CopySign(rounded * PowerOfTwo(first) * PowerOfTwo(exponent - first), high);
    }

    public float ToSingle() => (float)ToDouble();
}
