namespace Supprocom.CSharp2CUDA.Functions;

public static partial class wmma
{
    private static class ExactDot
    {
        public static Half ToHalf(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf) =>
            BitConverter.UInt16BitsToHalf((ushort)AccumulateBits(c, aRow, bCol, BinaryFormat.Half, satf));

        public static float ToSingle(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf) =>
            BitConverter.UInt32BitsToSingle((uint)AccumulateBits(c, aRow, bCol, BinaryFormat.Single, satf));

        public static double ToDouble(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf) =>
            BitConverter.UInt64BitsToDouble(AccumulateBits(c, aRow, bCol, BinaryFormat.Double, satf));

        private static ulong AccumulateBits(
            double c,
            ReadOnlySpan<double> aRow,
            ReadOnlySpan<double> bCol,
            in BinaryFormat format,
            bool satf)
        {
            var sum = default(ExactSum);
            sum.Add(c);
            for (var k = 0; k < aRow.Length; k++)
            {
                sum.AddProduct(aRow[k], bCol[k]);
            }

            var bits = sum.ToBits(format, rounding_mode.round_ties_to_even, satf);

            // Unlike a tile sum, NaN is positive here, and satf turns NaN into 0 and infinity into the largest number.
            var magnitude = bits & ~format.SignBit;
            if (magnitude > format.OverflowBits)
            {
                return satf ? 0UL : magnitude;
            }

            return satf && magnitude == format.OverflowBits ? bits - 1UL : bits;
        }
    }
}
