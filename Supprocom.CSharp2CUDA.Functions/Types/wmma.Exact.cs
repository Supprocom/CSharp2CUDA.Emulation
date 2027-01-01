namespace Supprocom.CSharp2CUDA.Functions;

public static partial class wmma
{
    private static class ExactDot
    {
        /// <summary><c>c</c> plus the dot product, rounded once to the accumulator type <typeparamref name="T"/>.</summary>
        public static T Round<T>(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf)
            where T : unmanaged
        {
            var format = typeof(T) == typeof(Half) ? BinaryFormat.Half
                : typeof(T) == typeof(float) ? BinaryFormat.Single
                : BinaryFormat.Double;
            var sum = default(ExactSum);
            sum.Add(c);
            for (var k = 0; k < aRow.Length; k++)
            {
                sum.AddProduct(aRow[k], bCol[k]);
            }

            var bits = sum.ToBits(format, rounding_mode.round_ties_to_even);

            // satf turns NaN into 0 and infinity into the largest number.
            var magnitude = bits & ~format.SignBit;
            if (satf && magnitude >= format.OverflowBits)
            {
                bits = magnitude == format.OverflowBits ? bits - 1 : 0UL;
            }

            return Numbers<T>.Of.WriteRawBits(bits);
        }
    }
}
