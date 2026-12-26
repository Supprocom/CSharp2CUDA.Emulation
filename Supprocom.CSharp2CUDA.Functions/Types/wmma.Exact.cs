using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class wmma
{
    private static class ExactDot
    {
        // UGG override: UGG7001
        // Why: these are the fixed IEEE 754 binary16, binary32, and binary64 significand widths, smallest subnormal exponents, and infinity/sign/quiet-NaN bit patterns; K is at most 16 across all floating-point WMMA shapes, giving at most 17 terms.
        private const int
            MaxTerms = 17,
            HalfPrecision = 11,
            HalfMinSubnormalExp = -24,
            FloatPrecision = 24,
            FloatMinSubnormalExp = -149,
            DoublePrecision = 53,
            DoubleMinSubnormalExp = -1074;

        // UGG override: UGG7001
        // Why: these are the fixed IEEE 754 binary16, binary32, and binary64 sign, infinity, and quiet-NaN bit patterns; overflow and NaN encoding cannot use other values.
        private const ulong
            HalfSignBit = 0x8000UL,
            HalfInfinityBits = 0x7C00UL,
            HalfQuietNanBits = 0x7E00UL,
            FloatSignBit = 0x80000000UL,
            FloatInfinityBits = 0x7F800000UL,
            FloatQuietNanBits = 0x7FC00000UL,
            DoubleSignBit = 0x8000000000000000UL,
            DoubleInfinityBits = 0x7FF0000000000000UL,
            DoubleQuietNanBits = 0x7FF8000000000000UL;

        private static readonly Format HalfFormat = new(HalfSignBit, HalfInfinityBits, HalfQuietNanBits, HalfPrecision, HalfMinSubnormalExp);
        private static readonly Format FloatFormat = new(FloatSignBit, FloatInfinityBits, FloatQuietNanBits, FloatPrecision, FloatMinSubnormalExp);
        private static readonly Format DoubleFormat = new(DoubleSignBit, DoubleInfinityBits, DoubleQuietNanBits, DoublePrecision, DoubleMinSubnormalExp);

        public static Half ToHalf(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf) =>
            BitConverter.UInt16BitsToHalf((ushort)AccumulateBits(c, aRow, bCol, HalfFormat, satf));

        public static float ToSingle(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf) =>
            BitConverter.UInt32BitsToSingle((uint)AccumulateBits(c, aRow, bCol, FloatFormat, satf));

        public static double ToDouble(double c, ReadOnlySpan<double> aRow, ReadOnlySpan<double> bCol, bool satf) =>
            BitConverter.UInt64BitsToDouble(AccumulateBits(c, aRow, bCol, DoubleFormat, satf));

        private static ulong AccumulateBits(
            double c,
            ReadOnlySpan<double> aRow,
            ReadOnlySpan<double> bCol,
            Format format,
            bool satf)
        {
            Span<Term> terms = stackalloc Term[MaxTerms];
            var state = default(AccumState);
            if (!AddScalar(c, terms, ref state) || !AddProducts(aRow, bCol, terms, ref state))
            {
                return satf ? 0UL : format.QuietNanBits;
            }

            if (state.SawPosInf && state.SawNegInf)
            {
                return satf ? 0UL : format.QuietNanBits;
            }

            if (state.SawPosInf)
            {
                return satf ? format.InfinityBits - 1UL : format.InfinityBits;
            }

            if (state.SawNegInf)
            {
                return format.SignBit | (satf ? format.InfinityBits - 1UL : format.InfinityBits);
            }

            if (state.Count == 0)
            {
                return state.AllNegZero ? format.SignBit : 0UL;
            }

            return SumAndRound(terms[..state.Count], format, satf);
        }

        private static bool AddScalar(double c, Span<Term> terms, ref AccumState state)
        {
            state.AllNegZero = true;
            if (double.IsNaN(c))
            {
                return false;
            }

            if (double.IsPositiveInfinity(c))
            {
                state.SawPosInf = true;
                state.AllNegZero = false;
                return true;
            }

            if (double.IsNegativeInfinity(c))
            {
                state.SawNegInf = true;
                state.AllNegZero = false;
                return true;
            }

            if (c == 0.0)
            {
                if (!double.IsNegative(c))
                {
                    state.AllNegZero = false;
                }

                return true;
            }

            state.AllNegZero = false;
            var (negative, significand, exponent) = ExactRounding.Split(c);
            terms[state.Count++] = new Term(negative, significand, exponent);
            return true;
        }

        private static bool AddProducts(
            ReadOnlySpan<double> aRow,
            ReadOnlySpan<double> bCol,
            Span<Term> terms,
            ref AccumState state)
        {
            for (var k = 0; k < aRow.Length; k++)
            {
                var x = aRow[k];
                var y = bCol[k];
                if (double.IsNaN(x) || double.IsNaN(y))
                {
                    return false;
                }

                var xInf = double.IsInfinity(x);
                var yInf = double.IsInfinity(y);
                var xZero = x == 0.0;
                var yZero = y == 0.0;
                if ((xInf && yZero) || (xZero && yInf))
                {
                    return false;
                }

                var negative = double.IsNegative(x) != double.IsNegative(y);
                if (xInf || yInf)
                {
                    state.AllNegZero = false;
                    if (negative)
                    {
                        state.SawNegInf = true;
                    }
                    else
                    {
                        state.SawPosInf = true;
                    }
                }
                else if (xZero || yZero)
                {
                    if (!negative)
                    {
                        state.AllNegZero = false;
                    }
                }
                else
                {
                    state.AllNegZero = false;
                    var (_, xs, xe) = ExactRounding.Split(x);
                    var (_, ys, ye) = ExactRounding.Split(y);
                    terms[state.Count++] = new Term(negative, (UInt128)xs * ys, xe + ye);
                }
            }

            return true;
        }

        private static ulong SumAndRound(ReadOnlySpan<Term> terms, Format format, bool satf)
        {
            var minExp = terms[0].Exponent;
            foreach (ref readonly var term in terms[1..])
            {
                if (term.Exponent < minExp)
                {
                    minExp = term.Exponent;
                }
            }

            var total = BigInteger.Zero;
            foreach (ref readonly var term in terms)
            {
                var magnitude = ToBigInteger(term.Significand) << (term.Exponent - minExp);
                total = term.Negative ? total - magnitude : total + magnitude;
            }

            if (total.IsZero)
            {
                return 0UL;
            }

            var negative = total.Sign < 0;
            var absTotal = negative ? -total : total;
            return RoundToBits(negative, absTotal, minExp, format, satf);
        }

        private static ulong RoundToBits(bool negative, BigInteger magnitude, int exponent, Format format, bool satf)
        {
            var bitLength = (int)magnitude.GetBitLength();
            var quantum = Math.Max(exponent + bitLength - format.Precision, format.MinSubnormalExp);
            var shift = quantum - exponent;

            ulong kept;
            bool half;
            bool rest;
            if (shift <= 0)
            {
                kept = (ulong)(magnitude << -shift);
                half = false;
                rest = false;
            }
            else if (shift <= bitLength)
            {
                kept = (ulong)(magnitude >> shift);
                var halfBit = BigInteger.One << (shift - 1);
                half = !(magnitude & halfBit).IsZero;
                rest = !(magnitude & (halfBit - 1)).IsZero;
            }
            else
            {
                kept = 0UL;
                half = false;
                rest = true;
            }

            if (half && (rest || (kept & 1UL) != 0UL))
            {
                kept++;
            }

            var field = (long)quantum - format.MinSubnormalExp;
            var maxField = format.InfinityBits >> (format.Precision - 1);
            if (field < (long)maxField)
            {
                var bits = ((ulong)field << (format.Precision - 1)) + kept;
                if (bits < format.InfinityBits)
                {
                    return (negative ? format.SignBit : 0UL) | bits;
                }
            }

            var overflow = satf ? format.InfinityBits - 1UL : format.InfinityBits;
            return (negative ? format.SignBit : 0UL) | overflow;
        }

        private static BigInteger ToBigInteger(UInt128 value)
        {
            var hi = (ulong)(value >> 64);
            var lo = (ulong)value;
            return hi == 0UL ? new BigInteger(lo) : (new BigInteger(hi) << 64) | new BigInteger(lo);
        }

        [StructLayout(LayoutKind.Auto)]
        private readonly struct Format(ulong signBit, ulong infinityBits, ulong quietNanBits, int precision, int minSubnormalExp)
        {
            public readonly ulong SignBit = signBit;
            public readonly ulong InfinityBits = infinityBits;
            public readonly ulong QuietNanBits = quietNanBits;
            public readonly int Precision = precision;
            public readonly int MinSubnormalExp = minSubnormalExp;
        }

        private readonly struct Term(bool negative, UInt128 significand, int exponent)
        {
            public readonly bool Negative = negative;
            public readonly UInt128 Significand = significand;
            public readonly int Exponent = exponent;
        }

        private struct AccumState
        {
            public int Count;
            public bool SawPosInf;
            public bool SawNegInf;
            public bool AllNegZero;
        }
    }
}
