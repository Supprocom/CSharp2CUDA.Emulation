using System.Numerics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>The DPX calls against their definitions, with every value and sum worked out in BigInteger.</summary>
public sealed class DpxTests
{
    [Fact]
    public void TheGuidesExamples()
    {
        Assert.Equal(8, CudaCalls.__vimax3_s32_relu(-15, 8, 5));
        Assert.Equal(0, CudaCalls.__vimax3_s32_relu(-15, -2, -4));
        Assert.Equal(1, CudaCalls.__viaddmax_s32_relu(-5, 6, -2));
        Assert.Equal(0, CudaCalls.__viaddmax_s32_relu(-5, 4, -2));
        Assert.Equal(6U, CudaCalls.__vibmin_u32(9, 6, out var smaller));

        // The guide's comment says true here; the Math API says pred is a <= b, and that is followed.
        Assert.False(smaller);
        Assert.Equal(0x00070006U, CudaCalls.__vimax3_u16x2(0x00050002, 0x00070004, 0x00020006));
    }

    [Fact]
    public void ThirtyTwoBitCalls()
    {
        foreach (var (a, b, c) in Triples())
        {
            var (i, j, k) = ((int)a, (int)b, (int)c);
            BigInteger sa = i, sb = j, sc = k;
            BigInteger signedSum = Wrap(sa + sb, 32, signed: true);
            BigInteger unsignedSum = Wrap((BigInteger)a + b, 32, signed: false);

            Assert.Equal(Max(sa, sb, sc), CudaCalls.__vimax3_s32(i, j, k));
            Assert.Equal(Min(sa, sb, sc), CudaCalls.__vimin3_s32(i, j, k));
            Assert.Equal(Max(a, b, c), CudaCalls.__vimax3_u32(a, b, c));
            Assert.Equal(Min(a, b, c), CudaCalls.__vimin3_u32(a, b, c));
            Assert.Equal(Max(sa, sb, sc, 0), CudaCalls.__vimax3_s32_relu(i, j, k));
            Assert.Equal(BigInteger.Max(Min(sa, sb, sc), 0), CudaCalls.__vimin3_s32_relu(i, j, k));
            Assert.Equal(Max(sa, sb, 0), CudaCalls.__vimax_s32_relu(i, j));
            Assert.Equal(BigInteger.Max(Min(sa, sb), 0), CudaCalls.__vimin_s32_relu(i, j));
            Assert.Equal(Max(signedSum, sc), CudaCalls.__viaddmax_s32(i, j, k));
            Assert.Equal(Min(signedSum, sc), CudaCalls.__viaddmin_s32(i, j, k));
            Assert.Equal(Max(unsignedSum, c), CudaCalls.__viaddmax_u32(a, b, c));
            Assert.Equal(Min(unsignedSum, c), CudaCalls.__viaddmin_u32(a, b, c));
            Assert.Equal(Max(signedSum, sc, 0), CudaCalls.__viaddmax_s32_relu(i, j, k));
            Assert.Equal(BigInteger.Max(Min(signedSum, sc), 0), CudaCalls.__viaddmin_s32_relu(i, j, k));

            Assert.Equal(Max(sa, sb), CudaCalls.__vibmax_s32(i, j, out var atLeast));
            Assert.Equal(Min(sa, sb), CudaCalls.__vibmin_s32(i, j, out var atMost));
            Assert.Equal((i >= j, i <= j), (atLeast, atMost));
            Assert.Equal(Max(a, b), CudaCalls.__vibmax_u32(a, b, out atLeast));
            Assert.Equal(Min(a, b), CudaCalls.__vibmin_u32(a, b, out atMost));
            Assert.Equal((a >= b, a <= b), (atLeast, atMost));
        }
    }

    [Fact]
    public void SixteenBitPairCallsWorkOnEachHalf()
    {
        foreach (var (a, b, c) in Triples())
        {
            Halves(CudaCalls.__vimax3_s16x2(a, b, c), true, (x, y, z) => Max(x, y, z));
            Halves(CudaCalls.__vimin3_s16x2(a, b, c), true, (x, y, z) => Min(x, y, z));
            Halves(CudaCalls.__vimax3_u16x2(a, b, c), false, (x, y, z) => Max(x, y, z));
            Halves(CudaCalls.__vimin3_u16x2(a, b, c), false, (x, y, z) => Min(x, y, z));
            Halves(CudaCalls.__vimax3_s16x2_relu(a, b, c), true, (x, y, z) => Max(x, y, z, 0));
            Halves(CudaCalls.__vimin3_s16x2_relu(a, b, c), true, (x, y, z) => BigInteger.Max(Min(x, y, z), 0));
            Halves(CudaCalls.__vimax_s16x2_relu(a, b), true, (x, y, _) => Max(x, y, 0));
            Halves(CudaCalls.__vimin_s16x2_relu(a, b), true, (x, y, _) => BigInteger.Max(Min(x, y), 0));
            Halves(CudaCalls.__viaddmax_s16x2(a, b, c), true, (x, y, z) => Max(Wrap(x + y, 16, true), z));
            Halves(CudaCalls.__viaddmin_s16x2(a, b, c), true, (x, y, z) => Min(Wrap(x + y, 16, true), z));
            Halves(CudaCalls.__viaddmax_u16x2(a, b, c), false, (x, y, z) => Max(Wrap(x + y, 16, false), z));
            Halves(CudaCalls.__viaddmin_u16x2(a, b, c), false, (x, y, z) => Min(Wrap(x + y, 16, false), z));
            Halves(CudaCalls.__viaddmax_s16x2_relu(a, b, c), true, (x, y, z) => Max(Wrap(x + y, 16, true), z, 0));
            Halves(CudaCalls.__viaddmin_s16x2_relu(a, b, c), true, (x, y, z) => BigInteger.Max(Min(Wrap(x + y, 16, true), z), 0));

            Halves(CudaCalls.__vibmax_s16x2(a, b, out var highMax, out var lowMax), true, (x, y, _) => Max(x, y));
            Assert.Equal(((short)(a >> 16) >= (short)(b >> 16), (short)a >= (short)b), (highMax, lowMax));
            Halves(CudaCalls.__vibmin_s16x2(a, b, out var highMin, out var lowMin), true, (x, y, _) => Min(x, y));
            Assert.Equal(((short)(a >> 16) <= (short)(b >> 16), (short)a <= (short)b), (highMin, lowMin));
            Halves(CudaCalls.__vibmax_u16x2(a, b, out highMax, out lowMax), false, (x, y, _) => Max(x, y));
            Assert.Equal((a >> 16 >= b >> 16, (ushort)a >= (ushort)b), (highMax, lowMax));
            Halves(CudaCalls.__vibmin_u16x2(a, b, out highMin, out lowMin), false, (x, y, _) => Min(x, y));
            Assert.Equal((a >> 16 <= b >> 16, (ushort)a <= (ushort)b), (highMin, lowMin));

            void Halves(uint actual, bool signed, Func<BigInteger, BigInteger, BigInteger, BigInteger> definition)
            {
                var expected = 0U;
                foreach (var shift in (int[])[0, 16])
                {
                    var value = definition(
                        Wrap(a >> shift, 16, signed), Wrap(b >> shift, 16, signed), Wrap(c >> shift, 16, signed));
                    expected |= (uint)(ushort)Wrap(value, 16, false) << shift;
                }

                Assert.Equal(expected, actual);
            }
        }
    }

    private static IEnumerable<(uint A, uint B, uint C)> Triples()
    {
        foreach (var a in Inputs.Edges32)
        {
            foreach (var b in Inputs.Edges32)
            {
                foreach (var c in Inputs.Edges32)
                {
                    yield return (a, b, c);
                }
            }
        }

        foreach (var random in Inputs.Random(21, 2000))
        {
            yield return ((uint)random, (uint)(random >> 32), (uint)(random >> 13));
        }
    }

    // The low bits of the value, read as a signed or unsigned number of that width.
    private static BigInteger Wrap(BigInteger value, int width, bool signed)
    {
        var low = value & ((BigInteger.One << width) - 1);
        return signed && low >= BigInteger.One << (width - 1) ? low - (BigInteger.One << width) : low;
    }

    private static BigInteger Max(params ReadOnlySpan<BigInteger> values)
    {
        var result = values[0];
        foreach (ref readonly var value in values)
        {
            result = BigInteger.Max(result, value);
        }

        return result;
    }

    private static BigInteger Min(params ReadOnlySpan<BigInteger> values)
    {
        var result = values[0];
        foreach (ref readonly var value in values)
        {
            result = BigInteger.Min(result, value);
        }

        return result;
    }
}
