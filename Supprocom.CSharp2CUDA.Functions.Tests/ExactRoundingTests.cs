using System.Numerics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class ExactRoundingTests
{
    private static readonly ExactRounding.Mode[] Modes = Enum.GetValues<ExactRounding.Mode>();

    [Fact]
    public void RandomNumbersAcrossBothFormats()
    {
        var index = 0;
        foreach (var random in Inputs.Random(11, 1500))
        {
            var more = Inputs.Random(random, 2).ToArray();
            var length = 1 + (int)(random % 128);

            // Exactly that many bits: the top one is set.
            var significand = (new UInt128(more[0], more[1]) >> (128 - length)) | (UInt128.One << (length - 1));
            var sticky = length >= 54 && (random & 0x100) != 0;

            // Around the denormals, ordinary numbers and the overflow of float and of double.
            int[] tops = [-1076, -1022, -150, -126, 0, 128, 1024];
            var top = tops[index++ % tops.Length] + (int)((random >> 16) % 9) - 4;
            Check(significand, top - length, sticky);
        }
    }

    [Fact]
    public void NumbersOnAndBesideEveryBoundary()
    {
        // Half units of the last place, one bit above and below, at both ends of both formats.
        foreach (var precision in (int[])[24, 53])
        {
            ulong[] kepts =
            [
                0, 1, 2, 3, (1UL << (precision - 1)) - 1, 1UL << (precision - 1), (1UL << (precision - 1)) + 1,
                (1UL << precision) - 2, (1UL << precision) - 1,
            ];
            int[] quanta = precision == 24 ? [-149, -148, -23, 0, 103, 104, 105] : [-1074, -1073, -52, 0, 970, 971, 972];
            foreach (var kept in kepts)
            {
                foreach (var quantum in quanta)
                {
                    var half = (UInt128)kept << 60 | (UInt128.One << 59);
                    foreach (var significand in (UInt128[])[(UInt128)kept << 60, half - 1, half, half + 1])
                    {
                        Check(significand, quantum - 60, false);

                        // With a sticky part, only numbers long enough for it.
                        if (significand >> 53 != 0)
                        {
                            Check(significand, quantum - 60, true);
                        }
                    }
                }
            }
        }
    }

    [Fact]
    public void SignedZeroAndTheWholeRangeOfShifts()
    {
        foreach (var mode in Modes)
        {
            foreach (var negative in (bool[])[false, true])
            {
                var zero = negative ? -0.0 : 0.0;
                Same(zero, ExactRounding.ToDouble(negative, 0, 5, false, mode));
                Same((float)zero, ExactRounding.ToSingle(negative, 0, -5, false, mode));
            }
        }

        // A number far below the smallest denormal, with 127, 128, 129 and more bits to drop.
        foreach (var exponent in (int[])[-1200, -1202, -1203, -5000])
        {
            Check(UInt128.MaxValue, exponent, false);
            Check(UInt128.One, exponent, false);
        }

        Check(UInt128.MaxValue, 1000, true);
        Check(UInt128.MaxValue, -1300, true);
        Check(UInt128.One, 5000, false);
    }

    [Fact]
    public void DoublesSplitAndJoinAgain()
    {
        foreach (var bits in Inputs.Values64)
        {
            var x = BitConverter.UInt64BitsToDouble(bits);
            if (double.IsFinite(x))
            {
                var (negative, significand, exponent) = ExactRounding.Split(x);
                Same(x, ExactRounding.ToDouble(negative, significand, exponent, false, ExactRounding.Mode.TowardZero));
            }
        }
    }

    private static void Check(UInt128 significand, int exponent, bool sticky)
    {
        // The sticky part is taken as half a unit; any value inside the unit rounds the same way.
        var magnitude = ((BigInteger)significand * 2) + (sticky ? 1 : 0);
        var shift = exponent - 1 + ReferenceRounding.Scale;

        // Below 2^-Scale every number rounds like one unit there: zero or the smallest denormal.
        var scaled = shift >= 0 ? magnitude << shift : BigInteger.Max(magnitude >> -shift, magnitude.Sign);
        foreach (var mode in Modes)
        {
            foreach (var negative in (bool[])[false, true])
            {
                Same(
                    ReferenceRounding.ToDouble(scaled, negative, mode),
                    ExactRounding.ToDouble(negative, significand, exponent, sticky, mode));
                Same(
                    ReferenceRounding.ToSingle(scaled, negative, mode),
                    ExactRounding.ToSingle(negative, significand, exponent, sticky, mode));
            }
        }
    }

    private static void Same(double expected, double actual) =>
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual));

    private static void Same(float expected, float actual) =>
        Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual));
}
