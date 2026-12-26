using System.Numerics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatArithmeticTests
{
    private static Half H(ushort bits) => BitConverter.UInt16BitsToHalf(bits);
    private static ushort HB(Half value) => BitConverter.HalfToUInt16Bits(value);
    private static BFloat16 B(ushort bits) => new(bits);

    [Fact]
    public void HalfFmaMatchesExactRoundingRowOnScalarAndPair()
    {
        // half fma a b c right 0x3C01 (via float: 0x3C00; unfused: 0x3C00)
        Assert.Equal((ushort)0x3C01, HB(CudaCalls.__hfma(H(0x3E00), H(0x3956), H(0x0001))));
        var pair = CudaCalls.__hfma2(
            new Half2(H(0x3E00), H(0x3C00)),
            new Half2(H(0x3956), H(0x3E00)),
            new Half2(H(0x0001), H(0x0001)));
        Assert.Equal((ushort)0x3C01, HB(pair.x));
        Assert.Equal((ushort)0x3E00, HB(pair.y));

        var swapped = CudaCalls.__hfma2(
            new Half2(H(0x3C00), H(0x3E00)),
            new Half2(H(0x3E00), H(0x3956)),
            new Half2(H(0x0001), H(0x0001)));
        Assert.Equal((ushort)0x3E00, HB(swapped.x));
        Assert.Equal((ushort)0x3C01, HB(swapped.y));
    }

    [Fact]
    public void BFloat16FmaMatchesExactRoundingRowOnScalarAndPair()
    {
        // bf16 fma a b c right 0x3F83 (via float or double: 0x3F82)
        Assert.Equal((ushort)0x3F83, CudaCalls.__hfma(B(0x3F90), B(0x3F68), B(0x0D80)).Bits);
        var pair = CudaCalls.__hfma2(
            new BFloat16x2(B(0x3F90), B(0x3F80)),
            new BFloat16x2(B(0x3F68), B(0x4000)),
            new BFloat16x2(B(0x0D80), B(0x3F80)));
        Assert.Equal((ushort)0x3F83, pair.x.Bits);
        Assert.Equal((ushort)0x4040, pair.y.Bits);

        var swapped = CudaCalls.__hfma2(
            new BFloat16x2(B(0x3F80), B(0x3F90)),
            new BFloat16x2(B(0x4000), B(0x3F68)),
            new BFloat16x2(B(0x3F80), B(0x0D80)));
        Assert.Equal((ushort)0x4040, swapped.x.Bits);
        Assert.Equal((ushort)0x3F83, swapped.y.Bits);
    }

    [Theory]
    [InlineData((ushort)0x3C00, (ushort)0x1000, (ushort)0x3C00)]
    [InlineData((ushort)0x3C01, (ushort)0x1000, (ushort)0x3C02)]
    [InlineData((ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7C00)]
    [InlineData((ushort)0x8000, (ushort)0x8000, (ushort)0x8000)]
    [InlineData((ushort)0x8000, (ushort)0x0000, (ushort)0x0000)]
    public void HalfAddMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, HB(CudaCalls.__hadd(H(a), H(b))));
        Assert.Equal(expected, HB(CudaCalls.__hadd_rn(H(a), H(b))));

        var r = CudaCalls.__hadd2(new Half2(H(a), H(0x3C00)), new Half2(H(b), H(0x4000)));
        Assert.Equal(expected, HB(r.x));
        Assert.Equal((ushort)0x4200, HB(r.y));

        var rSwapped = CudaCalls.__hadd2_rn(new Half2(H(0x3C00), H(a)), new Half2(H(0x4000), H(b)));
        Assert.Equal((ushort)0x4200, HB(rSwapped.x));
        Assert.Equal(expected, HB(rSwapped.y));
    }

    [Theory]
    [InlineData((ushort)0x3F80, (ushort)0x3B80, (ushort)0x3F80)]
    [InlineData((ushort)0x3F81, (ushort)0x3B80, (ushort)0x3F82)]
    [InlineData((ushort)0x7F7F, (ushort)0x7F7F, (ushort)0x7F80)]
    [InlineData((ushort)0x8000, (ushort)0x8000, (ushort)0x8000)]
    [InlineData((ushort)0x8000, (ushort)0x0000, (ushort)0x0000)]
    public void BFloat16AddMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, CudaCalls.__hadd(B(a), B(b)).Bits);
        Assert.Equal(expected, CudaCalls.__hadd_rn(B(a), B(b)).Bits);

        var r = CudaCalls.__hadd2(new BFloat16x2(B(a), B(0x3F80)), new BFloat16x2(B(b), B(0x4000)));
        Assert.Equal(expected, r.x.Bits);
        Assert.Equal((ushort)0x4040, r.y.Bits);

        var rSwapped = CudaCalls.__hadd2_rn(new BFloat16x2(B(0x3F80), B(a)), new BFloat16x2(B(0x4000), B(b)));
        Assert.Equal((ushort)0x4040, rSwapped.x.Bits);
        Assert.Equal(expected, rSwapped.y.Bits);
    }

    [Theory]
    [InlineData((ushort)0x3C00, (ushort)0x9000, (ushort)0x3C00)]
    [InlineData((ushort)0x3C01, (ushort)0x9000, (ushort)0x3C02)]
    [InlineData((ushort)0x4000, (ushort)0x3C00, (ushort)0x3C00)]
    [InlineData((ushort)0x0000, (ushort)0x0000, (ushort)0x0000)]
    [InlineData((ushort)0x8000, (ushort)0x0000, (ushort)0x8000)]
    public void HalfSubMatchesExpectedOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, HB(CudaCalls.__hsub(H(a), H(b))));
        Assert.Equal(expected, HB(CudaCalls.__hsub_rn(H(a), H(b))));

        var r = CudaCalls.__hsub2(new Half2(H(a), H(0x4200)), new Half2(H(b), H(0x3C00)));
        Assert.Equal(expected, HB(r.x));
        Assert.Equal((ushort)0x4000, HB(r.y));

        var rSwapped = CudaCalls.__hsub2_rn(new Half2(H(0x4200), H(a)), new Half2(H(0x3C00), H(b)));
        Assert.Equal((ushort)0x4000, HB(rSwapped.x));
        Assert.Equal(expected, HB(rSwapped.y));
    }

    [Theory]
    [InlineData((ushort)0x3F80, (ushort)0xBB80, (ushort)0x3F80)]
    [InlineData((ushort)0x3F81, (ushort)0xBB80, (ushort)0x3F82)]
    [InlineData((ushort)0x4000, (ushort)0x3F80, (ushort)0x3F80)]
    [InlineData((ushort)0x0000, (ushort)0x0000, (ushort)0x0000)]
    [InlineData((ushort)0x8000, (ushort)0x0000, (ushort)0x8000)]
    public void BFloat16SubMatchesExpectedOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, CudaCalls.__hsub(B(a), B(b)).Bits);
        Assert.Equal(expected, CudaCalls.__hsub_rn(B(a), B(b)).Bits);

        var r = CudaCalls.__hsub2(new BFloat16x2(B(a), B(0x4040)), new BFloat16x2(B(b), B(0x3F80)));
        Assert.Equal(expected, r.x.Bits);
        Assert.Equal((ushort)0x4000, r.y.Bits);

        var rSwapped = CudaCalls.__hsub2_rn(new BFloat16x2(B(0x4040), B(a)), new BFloat16x2(B(0x3F80), B(b)));
        Assert.Equal((ushort)0x4000, rSwapped.x.Bits);
        Assert.Equal(expected, rSwapped.y.Bits);
    }

    [Theory]
    [InlineData((ushort)0x0001, (ushort)0x3800, (ushort)0x0000)]
    [InlineData((ushort)0x0400, (ushort)0x3800, (ushort)0x0200)]
    [InlineData((ushort)0x7BFF, (ushort)0x4000, (ushort)0x7C00)]
    [InlineData((ushort)0x0003, (ushort)0x3800, (ushort)0x0002)]
    public void HalfMulMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, HB(CudaCalls.__hmul(H(a), H(b))));
        Assert.Equal(expected, HB(CudaCalls.__hmul_rn(H(a), H(b))));

        var r = CudaCalls.__hmul2(new Half2(H(a), H(0x4000)), new Half2(H(b), H(0x4200)));
        Assert.Equal(expected, HB(r.x));
        Assert.Equal((ushort)0x4600, HB(r.y));

        var rSwapped = CudaCalls.__hmul2_rn(new Half2(H(0x4000), H(a)), new Half2(H(0x4200), H(b)));
        Assert.Equal((ushort)0x4600, HB(rSwapped.x));
        Assert.Equal(expected, HB(rSwapped.y));
    }

    [Theory]
    [InlineData((ushort)0x0001, (ushort)0x3F00, (ushort)0x0000)]
    [InlineData((ushort)0x0080, (ushort)0x3F00, (ushort)0x0040)]
    [InlineData((ushort)0x7F7F, (ushort)0x4000, (ushort)0x7F80)]
    [InlineData((ushort)0x0003, (ushort)0x3F00, (ushort)0x0002)]
    public void BFloat16MulMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, CudaCalls.__hmul(B(a), B(b)).Bits);
        Assert.Equal(expected, CudaCalls.__hmul_rn(B(a), B(b)).Bits);

        var r = CudaCalls.__hmul2(new BFloat16x2(B(a), B(0x4000)), new BFloat16x2(B(b), B(0x4040)));
        Assert.Equal(expected, r.x.Bits);
        Assert.Equal((ushort)0x40C0, r.y.Bits);

        var rSwapped = CudaCalls.__hmul2_rn(new BFloat16x2(B(0x4000), B(a)), new BFloat16x2(B(0x4040), B(b)));
        Assert.Equal((ushort)0x40C0, rSwapped.x.Bits);
        Assert.Equal(expected, rSwapped.y.Bits);
    }

    [Theory]
    [InlineData((ushort)0x3C00, (ushort)0x4200, (ushort)0x3555)]
    [InlineData((ushort)0x0400, (ushort)0x4000, (ushort)0x0200)]
    [InlineData((ushort)0x3C00, (ushort)0x0000, (ushort)0x7C00)]
    [InlineData((ushort)0x3C00, (ushort)0x8000, (ushort)0xFC00)]
    public void HalfDivMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, HB(CudaCalls.__hdiv(H(a), H(b))));

        var r = CudaCalls.__h2div(new Half2(H(a), H(0x4600)), new Half2(H(b), H(0x4000)));
        Assert.Equal(expected, HB(r.x));
        Assert.Equal((ushort)0x4200, HB(r.y));

        var rSwapped = CudaCalls.__h2div(new Half2(H(0x4600), H(a)), new Half2(H(0x4000), H(b)));
        Assert.Equal((ushort)0x4200, HB(rSwapped.x));
        Assert.Equal(expected, HB(rSwapped.y));
    }

    [Theory]
    [InlineData((ushort)0x3F80, (ushort)0x4040, (ushort)0x3EAB)]
    [InlineData((ushort)0x0080, (ushort)0x4000, (ushort)0x0040)]
    [InlineData((ushort)0x3F80, (ushort)0x0000, (ushort)0x7F80)]
    [InlineData((ushort)0x3F80, (ushort)0x8000, (ushort)0xFF80)]
    public void BFloat16DivMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, CudaCalls.__hdiv(B(a), B(b)).Bits);

        var r = CudaCalls.__h2div(new BFloat16x2(B(a), B(0x40C0)), new BFloat16x2(B(b), B(0x4000)));
        Assert.Equal(expected, r.x.Bits);
        Assert.Equal((ushort)0x4040, r.y.Bits);

        var rSwapped = CudaCalls.__h2div(new BFloat16x2(B(0x40C0), B(a)), new BFloat16x2(B(0x4000), B(b)));
        Assert.Equal((ushort)0x4040, rSwapped.x.Bits);
        Assert.Equal(expected, rSwapped.y.Bits);
    }

    [Theory]
    [InlineData((ushort)0x7E00, (ushort)0x3C00, (ushort)0x0000)]
    [InlineData((ushort)0x8000, (ushort)0x8000, (ushort)0x0000)]
    [InlineData((ushort)0x3C00, (ushort)0x3C00, (ushort)0x3C00)]
    [InlineData((ushort)0xBC00, (ushort)0x0000, (ushort)0x0000)]
    [InlineData((ushort)0x3800, (ushort)0x3400, (ushort)0x3A00)]
    public void HalfAddSatMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, HB(CudaCalls.__hadd_sat(H(a), H(b))));
        var r = CudaCalls.__hadd2_sat(new Half2(H(a), H(0x3800)), new Half2(H(b), H(0x3800)));
        Assert.Equal(expected, HB(r.x));
        Assert.Equal((ushort)0x3C00, HB(r.y));

        var rSwapped = CudaCalls.__hadd2_sat(new Half2(H(0x3800), H(a)), new Half2(H(0x3800), H(b)));
        Assert.Equal((ushort)0x3C00, HB(rSwapped.x));
        Assert.Equal(expected, HB(rSwapped.y));
    }

    [Theory]
    [InlineData((ushort)0x7FC0, (ushort)0x3F80, (ushort)0x0000)]
    [InlineData((ushort)0x8000, (ushort)0x8000, (ushort)0x0000)]
    [InlineData((ushort)0x3F80, (ushort)0x3F80, (ushort)0x3F80)]
    [InlineData((ushort)0xBF80, (ushort)0x0000, (ushort)0x0000)]
    [InlineData((ushort)0x3F00, (ushort)0x3E80, (ushort)0x3F40)]
    public void BFloat16AddSatMatchesRowsOnScalarAndPair(ushort a, ushort b, ushort expected)
    {
        Assert.Equal(expected, CudaCalls.__hadd_sat(B(a), B(b)).Bits);
        var r = CudaCalls.__hadd2_sat(new BFloat16x2(B(a), B(0x3F00)), new BFloat16x2(B(b), B(0x3F00)));
        Assert.Equal(expected, r.x.Bits);
        Assert.Equal((ushort)0x3F80, r.y.Bits);

        var rSwapped = CudaCalls.__hadd2_sat(new BFloat16x2(B(0x3F00), B(a)), new BFloat16x2(B(0x3F00), B(b)));
        Assert.Equal((ushort)0x3F80, rSwapped.x.Bits);
        Assert.Equal(expected, rSwapped.y.Bits);
    }

    [Fact]
    public void HalfAndBFloat16SubSatAndMulSatMatchExpectedOnScalarAndPair()
    {
        Assert.Equal((ushort)0x3C00, HB(CudaCalls.__hmul_sat(H(0xC000), H(0xBC00))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hmul_sat(H(0x7E00), H(0x3C00))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hmul_sat(H(0x8000), H(0x3C00))));
        Assert.Equal((ushort)0x3800, HB(CudaCalls.__hmul_sat(H(0x3800), H(0x3C00))));
        var hm = CudaCalls.__hmul2_sat(new Half2(H(0xC000), H(0x8000)), new Half2(H(0xBC00), H(0x3C00)));
        Assert.Equal((ushort)0x3C00, HB(hm.x));
        Assert.Equal((ushort)0x0000, HB(hm.y));

        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hsub_sat(H(0x3C00), H(0x4000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hsub_sat(H(0x8000), H(0x0000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hsub_sat(H(0x7E00), H(0x3C00))));
        Assert.Equal((ushort)0x3C00, HB(CudaCalls.__hsub_sat(H(0x4400), H(0x4000))));
        var hs = CudaCalls.__hsub2_sat(new Half2(H(0x4400), H(0x8000)), new Half2(H(0x4000), H(0x0000)));
        Assert.Equal((ushort)0x3C00, HB(hs.x));
        Assert.Equal((ushort)0x0000, HB(hs.y));

        Assert.Equal((ushort)0x3F80, CudaCalls.__hmul_sat(B(0xC000), B(0xBF80)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hmul_sat(B(0x7FC0), B(0x3F80)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hmul_sat(B(0x8000), B(0x3F80)).Bits);
        var bm = CudaCalls.__hmul2_sat(new BFloat16x2(B(0xC000), B(0x8000)), new BFloat16x2(B(0xBF80), B(0x3F80)));
        Assert.Equal((ushort)0x3F80, bm.x.Bits);
        Assert.Equal((ushort)0x0000, bm.y.Bits);

        Assert.Equal((ushort)0x0000, CudaCalls.__hsub_sat(B(0x3F80), B(0x4000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hsub_sat(B(0x8000), B(0x0000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hsub_sat(B(0x7FC0), B(0x3F80)).Bits);
        Assert.Equal((ushort)0x3F80, CudaCalls.__hsub_sat(B(0x4080), B(0x4000)).Bits);
        var bs = CudaCalls.__hsub2_sat(new BFloat16x2(B(0x4080), B(0x8000)), new BFloat16x2(B(0x4000), B(0x0000)));
        Assert.Equal((ushort)0x3F80, bs.x.Bits);
        Assert.Equal((ushort)0x0000, bs.y.Bits);
    }

    [Fact]
    public void HalfAndBFloat16FmaSatAndReluMatchRowsOnScalarAndPair()
    {
        // Half _relu rows
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hfma_relu(H(0xBC00), H(0x3C00), H(0x0000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hfma_relu(H(0x8000), H(0x3C00), H(0x8000))));
        Assert.True(Half.IsNaN(CudaCalls.__hfma_relu(H(0x7E00), H(0x3C00), H(0x0000))));
        Assert.Equal((ushort)0x0010, HB(CudaCalls.__hfma_relu(H(0x3C01), H(0x3C01), H(0xBC02))));
        Assert.Equal((ushort)0x0010, HB(CudaCalls.__hfma_sat(H(0x3C01), H(0x3C01), H(0xBC02))));
        Assert.Equal((ushort)0x3C00, HB(CudaCalls.__hfma_sat(H(0x3E00), H(0x3956), H(0x0001))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hfma_sat(H(0x7E00), H(0x3C00), H(0x0000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hfma_sat(H(0x8000), H(0x3C00), H(0x8000))));

        var hRelu = CudaCalls.__hfma2_relu(
            new Half2(H(0xBC00), H(0x7E00)),
            new Half2(H(0x3C00), H(0x3C00)),
            new Half2(H(0x0000), H(0x0000)));
        Assert.Equal((ushort)0x0000, HB(hRelu.x));
        Assert.True(Half.IsNaN(hRelu.y));

        var hSat = CudaCalls.__hfma2_sat(
            new Half2(H(0x3E00), H(0x7E00)),
            new Half2(H(0x3956), H(0x3C00)),
            new Half2(H(0x0001), H(0x0000)));
        Assert.Equal((ushort)0x3C00, HB(hSat.x));
        Assert.Equal((ushort)0x0000, HB(hSat.y));

        // BFloat16 _relu and _sat rows
        Assert.Equal((ushort)0x0000, CudaCalls.__hfma_relu(B(0xBF80), B(0x3F80), B(0x0000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hfma_relu(B(0x8000), B(0x3F80), B(0x8000)).Bits);
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hfma_relu(B(0x7FC0), B(0x3F80), B(0x0000))));
        Assert.Equal((ushort)0x3880, CudaCalls.__hfma_relu(B(0x3F81), B(0x3F81), B(0xBF82)).Bits);
        Assert.Equal((ushort)0x3880, CudaCalls.__hfma_sat(B(0x3F81), B(0x3F81), B(0xBF82)).Bits);
        Assert.Equal((ushort)0x3F80, CudaCalls.__hfma_sat(B(0x3F90), B(0x3F68), B(0x0D80)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hfma_sat(B(0x7FC0), B(0x3F80), B(0x0000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hfma_sat(B(0x8000), B(0x3F80), B(0x8000)).Bits);

        var bRelu = CudaCalls.__hfma2_relu(
            new BFloat16x2(B(0xBF80), B(0x7FC0)),
            new BFloat16x2(B(0x3F80), B(0x3F80)),
            new BFloat16x2(B(0x0000), B(0x0000)));
        Assert.Equal((ushort)0x0000, bRelu.x.Bits);
        Assert.True(CudaCalls.__hisnan(bRelu.y));

        var bSat = CudaCalls.__hfma2_sat(
            new BFloat16x2(B(0x3F90), B(0x7FC0)),
            new BFloat16x2(B(0x3F68), B(0x3F80)),
            new BFloat16x2(B(0x0D80), B(0x0000)));
        Assert.Equal((ushort)0x3F80, bSat.x.Bits);
        Assert.Equal((ushort)0x0000, bSat.y.Bits);
    }

    [Fact]
    public void HalfAndBFloat16AbsAndNegFlipSignBitOnlyForAllInputs()
    {
        Assert.Equal((ushort)0xFD01, HB(CudaCalls.__hneg(H(0x7D01))));
        Assert.Equal((ushort)0x7D01, HB(CudaCalls.__habs(H(0xFD01))));

        for (var i = 0; i <= ushort.MaxValue; i++)
        {
            var bits = (ushort)i;
            var expectedAbs = (ushort)(bits & 0x7FFF);
            var expectedNeg = (ushort)(bits ^ 0x8000);

            Assert.Equal(expectedAbs, HB(CudaCalls.__habs(H(bits))));
            Assert.Equal(expectedNeg, HB(CudaCalls.__hneg(H(bits))));
            Assert.Equal(expectedAbs, CudaCalls.__habs(B(bits)).Bits);
            Assert.Equal(expectedNeg, CudaCalls.__hneg(B(bits)).Bits);

            var hp = CudaCalls.__habs2(new Half2(H(bits), H(expectedNeg)));
            Assert.Equal(expectedAbs, HB(hp.x));
            Assert.Equal(expectedAbs, HB(hp.y));

            var hn = CudaCalls.__hneg2(new Half2(H(bits), H(expectedNeg)));
            Assert.Equal(expectedNeg, HB(hn.x));
            Assert.Equal(bits, HB(hn.y));

            var bp = CudaCalls.__habs2(new BFloat16x2(B(bits), B(expectedNeg)));
            Assert.Equal(expectedAbs, bp.x.Bits);
            Assert.Equal(expectedAbs, bp.y.Bits);

            var bn = CudaCalls.__hneg2(new BFloat16x2(B(bits), B(expectedNeg)));
            Assert.Equal(expectedNeg, bn.x.Bits);
            Assert.Equal(bits, bn.y.Bits);
        }
    }

    [Fact]
    public void HalfAndBFloat16ComplexMultiplyAddMatchesTwoFmaOrder()
    {
        var halfResult = CudaCalls.__hcmadd(
            new Half2(H(0x3C01), H(0x0000)),
            new Half2(H(0x3C01), H(0x0000)),
            new Half2(H(0xBC02), H(0x0000)));
        Assert.Equal((ushort)0x0010, HB(halfResult.x));
        Assert.Equal((ushort)0x0000, HB(halfResult.y));

        var halfBoth = CudaCalls.__hcmadd(
            new Half2(H(0x3C01), H(0x3C01)),
            new Half2(H(0x3C01), H(0x0000)),
            new Half2(H(0xBC02), H(0xBC02)));
        Assert.Equal((ushort)0x0010, HB(halfBoth.x));
        Assert.Equal((ushort)0x0010, HB(halfBoth.y));

        // (-a.y) * b.y + (a.x * b.x + c.x) with nonzero imaginary product
        var halfImag = CudaCalls.__hcmadd(
            new Half2(H(0x3C00), H(0x4000)),
            new Half2(H(0x4200), H(0x4400)),
            new Half2(H(0x3C00), H(0x0000)));
        // x = (-2)*4 + (1*3 + 1) = -4 (0xC400), y = 2*3 + (1*4 + 0) = 10 (0x4900)
        Assert.Equal((ushort)0xC400, HB(halfImag.x));
        Assert.Equal((ushort)0x4900, HB(halfImag.y));

        var bfResult = CudaCalls.__hcmadd(
            new BFloat16x2(B(0x3F81), B(0x0000)),
            new BFloat16x2(B(0x3F81), B(0x0000)),
            new BFloat16x2(B(0xBF82), B(0x0000)));
        Assert.Equal((ushort)0x3880, bfResult.x.Bits);
        Assert.Equal((ushort)0x0000, bfResult.y.Bits);

        var bfBoth = CudaCalls.__hcmadd(
            new BFloat16x2(B(0x3F81), B(0x3F81)),
            new BFloat16x2(B(0x3F81), B(0x0000)),
            new BFloat16x2(B(0xBF82), B(0xBF82)));
        Assert.Equal((ushort)0x3880, bfBoth.x.Bits);
        Assert.Equal((ushort)0x3880, bfBoth.y.Bits);

        var bfImag = CudaCalls.__hcmadd(
            new BFloat16x2(B(0x3F80), B(0x4000)),
            new BFloat16x2(B(0x4040), B(0x4080)),
            new BFloat16x2(B(0x3F80), B(0x0000)));
        // x = -4 (0xC080), y = 10 (0x4120)
        Assert.Equal((ushort)0xC080, bfImag.x.Bits);
        Assert.Equal((ushort)0x4120, bfImag.y.Bits);
    }

    [Fact]
    public void HalfAndBFloat16FmaMatchIndependentBigIntegerReferenceAcrossGrid()
    {
        ushort[] halfSamples = [0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0x3956, 0x3C00, 0x3C01, 0x3E00, 0x7BFF, 0xFBFF];
        foreach (var a in halfSamples)
        {
            foreach (var b in halfSamples)
            {
                foreach (var c in halfSamples)
                {
                    var expected = ExactFma(a, b, c, expBits: 5, mantBits: 10);
                    Assert.Equal(expected, HB(CudaCalls.__hfma(H(a), H(b), H(c))));
                }
            }
        }

        ushort[] bfSamples = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x0D80, 0x3F68, 0x3F80, 0x3F81, 0x3F90, 0x7F7F, 0xFF7F];
        foreach (var a in bfSamples)
        {
            foreach (var b in bfSamples)
            {
                foreach (var c in bfSamples)
                {
                    var expected = ExactFma(a, b, c, expBits: 8, mantBits: 7);
                    Assert.Equal(expected, CudaCalls.__hfma(B(a), B(b), B(c)).Bits);
                }
            }
        }
    }

    private static (bool Neg, BigInteger Mag, int Exp) DecodeFinite(ushort bits, int expBits, int mantBits)
    {
        var bias = (1 << (expBits - 1)) - 1;
        var emin = 1 - bias;
        var neg = (bits >> (expBits + mantBits)) != 0;
        var expField = (bits >> mantBits) & ((1 << expBits) - 1);
        var frac = bits & ((1 << mantBits) - 1);
        if (expField == 0)
        {
            return (neg, frac, emin - mantBits);
        }

        return (neg, (1 << mantBits) | frac, expField - bias - mantBits);
    }

    private static ushort ExactFma(ushort ab, ushort bb, ushort cb, int expBits, int mantBits)
    {
        var (an, am, ae) = DecodeFinite(ab, expBits, mantBits);
        var (bn, bm, be) = DecodeFinite(bb, expBits, mantBits);
        var (cn, cm, ce) = DecodeFinite(cb, expBits, mantBits);

        var prodNeg = an != bn;
        var prodMag = am * bm;
        var prodExp = ae + be;
        var minExp = Math.Min(prodExp, ce);
        var prodSigned = prodNeg ? -(prodMag << (prodExp - minExp)) : prodMag << (prodExp - minExp);
        var cSigned = cn ? -(cm << (ce - minExp)) : cm << (ce - minExp);
        var total = prodSigned + cSigned;

        if (total.IsZero)
        {
            return prodMag.IsZero && cm.IsZero && prodNeg && cn ? (ushort)0x8000 : (ushort)0x0000;
        }

        return RoundExact(total, minExp, expBits, mantBits);
    }

    private static ushort RoundExact(BigInteger total, int minExp, int expBits, int mantBits)
    {
        var bias = (1 << (expBits - 1)) - 1;
        var emin = 1 - bias;
        var infBits = (ushort)(((1 << expBits) - 1) << mantBits);
        var sign = total.Sign < 0 ? (ushort)0x8000 : (ushort)0;
        var mag = BigInteger.Abs(total);
        var ex = Math.Max((int)mag.GetBitLength() - 1 + minExp, emin);
        var shift = mantBits - ex + minExp;

        BigInteger kept;
        bool half;
        bool rest;
        if (shift >= 0)
        {
            (kept, half, rest) = (mag << shift, false, false);
        }
        else
        {
            var right = -shift;
            kept = mag >> right;
            var halfMask = BigInteger.One << (right - 1);
            half = (mag & halfMask) != 0;
            rest = (mag & (halfMask - 1)) != 0;
        }

        if (half && (rest || !kept.IsEven))
        {
            kept++;
        }

        var precision = 1 << mantBits;
        if (kept == (precision << 1))
        {
            kept >>= 1;
            ex++;
        }

        if (ex > bias)
        {
            return (ushort)(sign | infBits);
        }

        return kept < precision
            ? (ushort)(sign | (int)kept)
            : (ushort)(sign | ((ex + bias) << mantBits) | (int)(kept - precision));
    }
}
