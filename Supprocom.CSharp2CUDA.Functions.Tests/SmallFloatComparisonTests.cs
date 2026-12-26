using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatComparisonTests
{
    private static Half H(ushort bits) => BitConverter.UInt16BitsToHalf(bits);
    private static ushort HB(Half value) => BitConverter.HalfToUInt16Bits(value);
    private static BFloat16 B(ushort bits) => new(bits);

    [Fact]
    public void HalfAndBFloat16OrderedAndUnorderedNanRows()
    {
        // __hne(NaN, 1.0) == false; __hneu(NaN, 1.0) == true
        Assert.False(CudaCalls.__hne(H(0x7E00), H(0x3C00)));
        Assert.True(CudaCalls.__hneu(H(0x7E00), H(0x3C00)));
        Assert.False(CudaCalls.__hne(B(0x7FC0), B(0x3F80)));
        Assert.True(CudaCalls.__hneu(B(0x7FC0), B(0x3F80)));

        // __hequ(NaN, 1.0) == true; __heq(NaN, 1.0) == false
        Assert.True(CudaCalls.__hequ(H(0x7E00), H(0x3C00)));
        Assert.False(CudaCalls.__heq(H(0x7E00), H(0x3C00)));
        Assert.True(CudaCalls.__hequ(B(0x7FC0), B(0x3F80)));
        Assert.False(CudaCalls.__heq(B(0x7FC0), B(0x3F80)));

        // __hge(NaN, NaN) == false; __hgeu(NaN, NaN) == true
        Assert.False(CudaCalls.__hge(H(0x7E00), H(0x7E00)));
        Assert.True(CudaCalls.__hgeu(H(0x7E00), H(0x7E00)));
        Assert.False(CudaCalls.__hge(B(0x7FC0), B(0x7FC0)));
        Assert.True(CudaCalls.__hgeu(B(0x7FC0), B(0x7FC0)));

        // __heq(-0, +0) == true
        Assert.True(CudaCalls.__heq(H(0x8000), H(0x0000)));
        Assert.True(CudaCalls.__heq(B(0x8000), B(0x0000)));
    }

    [Fact]
    public void HalfAndBFloat16MinAndMaxMatchNanAndSignedZeroRows()
    {
        // Half
        Assert.Equal((ushort)0xC000, HB(CudaCalls.__hmax(H(0x7E00), H(0xC000))));
        Assert.Equal((ushort)0xC000, HB(CudaCalls.__hmax(H(0xC000), H(0x7E00))));
        Assert.True(Half.IsNaN(CudaCalls.__hmax(H(0x7E00), H(0x7D01))));
        Assert.True(Half.IsNaN(CudaCalls.__hmax_nan(H(0x7E00), H(0xC000))));
        Assert.True(Half.IsNaN(CudaCalls.__hmax_nan(H(0xC000), H(0x7E00))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hmax(H(0x8000), H(0x0000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hmax(H(0x0000), H(0x8000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hmax_nan(H(0x8000), H(0x0000))));
        Assert.Equal((ushort)0x0000, HB(CudaCalls.__hmax_nan(H(0x0000), H(0x8000))));

        Assert.Equal((ushort)0xC000, HB(CudaCalls.__hmin(H(0x7E00), H(0xC000))));
        Assert.Equal((ushort)0xC000, HB(CudaCalls.__hmin(H(0xC000), H(0x7E00))));
        Assert.True(Half.IsNaN(CudaCalls.__hmin(H(0x7E00), H(0x7D01))));
        Assert.True(Half.IsNaN(CudaCalls.__hmin_nan(H(0x7E00), H(0xC000))));
        Assert.True(Half.IsNaN(CudaCalls.__hmin_nan(H(0xC000), H(0x7E00))));
        Assert.Equal((ushort)0x8000, HB(CudaCalls.__hmin(H(0x0000), H(0x8000))));
        Assert.Equal((ushort)0x8000, HB(CudaCalls.__hmin(H(0x8000), H(0x0000))));
        Assert.Equal((ushort)0x8000, HB(CudaCalls.__hmin_nan(H(0x0000), H(0x8000))));
        Assert.Equal((ushort)0x8000, HB(CudaCalls.__hmin_nan(H(0x8000), H(0x0000))));

        // BFloat16
        Assert.Equal((ushort)0xC000, CudaCalls.__hmax(B(0x7FC0), B(0xC000)).Bits);
        Assert.Equal((ushort)0xC000, CudaCalls.__hmax(B(0xC000), B(0x7FC0)).Bits);
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hmax(B(0x7FC0), B(0x7F81))));
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hmax_nan(B(0x7FC0), B(0xC000))));
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hmax_nan(B(0xC000), B(0x7FC0))));
        Assert.Equal((ushort)0x0000, CudaCalls.__hmax(B(0x8000), B(0x0000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hmax(B(0x0000), B(0x8000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hmax_nan(B(0x8000), B(0x0000)).Bits);
        Assert.Equal((ushort)0x0000, CudaCalls.__hmax_nan(B(0x0000), B(0x8000)).Bits);

        Assert.Equal((ushort)0xC000, CudaCalls.__hmin(B(0x7FC0), B(0xC000)).Bits);
        Assert.Equal((ushort)0xC000, CudaCalls.__hmin(B(0xC000), B(0x7FC0)).Bits);
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hmin(B(0x7FC0), B(0x7F81))));
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hmin_nan(B(0x7FC0), B(0xC000))));
        Assert.True(CudaCalls.__hisnan(CudaCalls.__hmin_nan(B(0xC000), B(0x7FC0))));
        Assert.Equal((ushort)0x8000, CudaCalls.__hmin(B(0x0000), B(0x8000)).Bits);
        Assert.Equal((ushort)0x8000, CudaCalls.__hmin(B(0x8000), B(0x0000)).Bits);
        Assert.Equal((ushort)0x8000, CudaCalls.__hmin_nan(B(0x0000), B(0x8000)).Bits);
        Assert.Equal((ushort)0x8000, CudaCalls.__hmin_nan(B(0x8000), B(0x0000)).Bits);
    }

    [Fact]
    public void PairMinMaxOperateIndependentlyPerComponent()
    {
        var hMax = CudaCalls.__hmax2(new Half2(H(0x7E00), H(0x8000)), new Half2(H(0xC000), H(0x0000)));
        Assert.Equal((ushort)0xC000, HB(hMax.x));
        Assert.Equal((ushort)0x0000, HB(hMax.y));

        var hMaxNan = CudaCalls.__hmax2_nan(new Half2(H(0x7E00), H(0x8000)), new Half2(H(0xC000), H(0x0000)));
        Assert.True(Half.IsNaN(hMaxNan.x));
        Assert.Equal((ushort)0x0000, HB(hMaxNan.y));

        var hMin = CudaCalls.__hmin2(new Half2(H(0x7E00), H(0x0000)), new Half2(H(0xC000), H(0x8000)));
        Assert.Equal((ushort)0xC000, HB(hMin.x));
        Assert.Equal((ushort)0x8000, HB(hMin.y));

        var hMinNan = CudaCalls.__hmin2_nan(new Half2(H(0x7E00), H(0x0000)), new Half2(H(0xC000), H(0x8000)));
        Assert.True(Half.IsNaN(hMinNan.x));
        Assert.Equal((ushort)0x8000, HB(hMinNan.y));

        var bMax = CudaCalls.__hmax2(new BFloat16x2(B(0x7FC0), B(0x8000)), new BFloat16x2(B(0xC000), B(0x0000)));
        Assert.Equal((ushort)0xC000, bMax.x.Bits);
        Assert.Equal((ushort)0x0000, bMax.y.Bits);

        var bMaxNan = CudaCalls.__hmax2_nan(new BFloat16x2(B(0x7FC0), B(0x8000)), new BFloat16x2(B(0xC000), B(0x0000)));
        Assert.True(CudaCalls.__hisnan(bMaxNan.x));
        Assert.Equal((ushort)0x0000, bMaxNan.y.Bits);

        var bMin = CudaCalls.__hmin2(new BFloat16x2(B(0x7FC0), B(0x0000)), new BFloat16x2(B(0xC000), B(0x8000)));
        Assert.Equal((ushort)0xC000, bMin.x.Bits);
        Assert.Equal((ushort)0x8000, bMin.y.Bits);

        var bMinNan = CudaCalls.__hmin2_nan(new BFloat16x2(B(0x7FC0), B(0x0000)), new BFloat16x2(B(0xC000), B(0x8000)));
        Assert.True(CudaCalls.__hisnan(bMinNan.x));
        Assert.Equal((ushort)0x8000, bMinNan.y.Bits);
    }

    [Fact]
    public void PairMaskFloatAndBoolRowsMatchSpec()
    {
        var ha = new Half2(H(0x3C00), H(0x3C00));
        var hb = new Half2(H(0x3C00), H(0x4000));
        Assert.Equal(0x0000FFFFu, CudaCalls.__heq2_mask(ha, hb));
        Assert.Equal(0xFFFF0000u, CudaCalls.__heq2_mask(new Half2(H(0x3C00), H(0x4000)), new Half2(H(0x4000), H(0x4000))));
        var heq = CudaCalls.__heq2(ha, hb);
        Assert.Equal((ushort)0x3C00, HB(heq.x));
        Assert.Equal((ushort)0x0000, HB(heq.y));
        Assert.False(CudaCalls.__hbneu2(ha, hb));

        var ba = new BFloat16x2(B(0x3F80), B(0x3F80));
        var bb = new BFloat16x2(B(0x3F80), B(0x4000));
        Assert.Equal(0x0000FFFFu, CudaCalls.__heq2_mask(ba, bb));
        Assert.Equal(0xFFFF0000u, CudaCalls.__heq2_mask(new BFloat16x2(B(0x3F80), B(0x4000)), new BFloat16x2(B(0x4000), B(0x4000))));
        var beq = CudaCalls.__heq2(ba, bb);
        Assert.Equal((ushort)0x3F80, beq.x.Bits);
        Assert.Equal((ushort)0x0000, beq.y.Bits);
        Assert.False(CudaCalls.__hbneu2(ba, bb));
    }

    [Fact]
    public void HalfAndBFloat16IsInfAndIsNanMatchAllBitPatterns()
    {
        Assert.Equal(-1, CudaCalls.__hisinf(H(0xFC00)));
        Assert.Equal(1, CudaCalls.__hisinf(H(0x7C00)));
        Assert.Equal(0, CudaCalls.__hisinf(H(0x7E00)));

        Assert.Equal(-1, CudaCalls.__hisinf(B(0xFF80)));
        Assert.Equal(1, CudaCalls.__hisinf(B(0x7F80)));
        Assert.Equal(0, CudaCalls.__hisinf(B(0x7FC0)));

        for (var i = 0; i <= ushort.MaxValue; i++)
        {
            var bits = (ushort)i;
            var expectedHalfInf = bits == 0xFC00 ? -1 : bits == 0x7C00 ? 1 : 0;
            var expectedHalfNan = (bits & 0x7FFF) > 0x7C00;
            Assert.Equal(expectedHalfInf, CudaCalls.__hisinf(H(bits)));
            Assert.Equal(expectedHalfNan, CudaCalls.__hisnan(H(bits)));
            var hn2 = CudaCalls.__hisnan2(new Half2(H(bits), H(0x3C00)));
            Assert.Equal(expectedHalfNan ? (ushort)0x3C00 : (ushort)0x0000, HB(hn2.x));
            Assert.Equal((ushort)0x0000, HB(hn2.y));

            var expectedBfInf = bits == 0xFF80 ? -1 : bits == 0x7F80 ? 1 : 0;
            var expectedBfNan = (bits & 0x7FFF) > 0x7F80;
            Assert.Equal(expectedBfInf, CudaCalls.__hisinf(B(bits)));
            Assert.Equal(expectedBfNan, CudaCalls.__hisnan(B(bits)));
            var bn2 = CudaCalls.__hisnan2(new BFloat16x2(B(0x3F80), B(bits)));
            Assert.Equal((ushort)0x0000, bn2.x.Bits);
            Assert.Equal(expectedBfNan ? (ushort)0x3F80 : (ushort)0x0000, bn2.y.Bits);
        }
    }

    [Fact]
    public void AllTwelveHalfComparisonFamiliesMatchFloatSemantics()
    {
        ushort[] samples = [0xFC00, 0xC000, 0x8001, 0x8000, 0x0000, 0x0001, 0x3C00, 0x4000, 0x7C00, 0x7E00, 0x7D01];
        foreach (var ab in samples)
        {
            foreach (var bb in samples)
            {
                var a = H(ab);
                var b = H(bb);
                var af = (float)a;
                var bf = (float)b;
                var nan = float.IsNaN(af) || float.IsNaN(bf);

                AssertHalfPredicate(a, b, nan ? false : af == bf, nan ? false : bf == af, CudaCalls.__heq, CudaCalls.__heq2, CudaCalls.__heq2_mask, CudaCalls.__hbeq2);
                AssertHalfPredicate(a, b, nan ? false : af != bf, nan ? false : bf != af, CudaCalls.__hne, CudaCalls.__hne2, CudaCalls.__hne2_mask, CudaCalls.__hbne2);
                AssertHalfPredicate(a, b, nan ? false : af < bf, nan ? false : bf < af, CudaCalls.__hlt, CudaCalls.__hlt2, CudaCalls.__hlt2_mask, CudaCalls.__hblt2);
                AssertHalfPredicate(a, b, nan ? false : af <= bf, nan ? false : bf <= af, CudaCalls.__hle, CudaCalls.__hle2, CudaCalls.__hle2_mask, CudaCalls.__hble2);
                AssertHalfPredicate(a, b, nan ? false : af > bf, nan ? false : bf > af, CudaCalls.__hgt, CudaCalls.__hgt2, CudaCalls.__hgt2_mask, CudaCalls.__hbgt2);
                AssertHalfPredicate(a, b, nan ? false : af >= bf, nan ? false : bf >= af, CudaCalls.__hge, CudaCalls.__hge2, CudaCalls.__hge2_mask, CudaCalls.__hbge2);

                AssertHalfPredicate(a, b, nan || af == bf, nan || bf == af, CudaCalls.__hequ, CudaCalls.__hequ2, CudaCalls.__hequ2_mask, CudaCalls.__hbequ2);
                AssertHalfPredicate(a, b, nan || af != bf, nan || bf != af, CudaCalls.__hneu, CudaCalls.__hneu2, CudaCalls.__hneu2_mask, CudaCalls.__hbneu2);
                AssertHalfPredicate(a, b, nan || af < bf, nan || bf < af, CudaCalls.__hltu, CudaCalls.__hltu2, CudaCalls.__hltu2_mask, CudaCalls.__hbltu2);
                AssertHalfPredicate(a, b, nan || af <= bf, nan || bf <= af, CudaCalls.__hleu, CudaCalls.__hleu2, CudaCalls.__hleu2_mask, CudaCalls.__hbleu2);
                AssertHalfPredicate(a, b, nan || af > bf, nan || bf > af, CudaCalls.__hgtu, CudaCalls.__hgtu2, CudaCalls.__hgtu2_mask, CudaCalls.__hbgtu2);
                AssertHalfPredicate(a, b, nan || af >= bf, nan || bf >= af, CudaCalls.__hgeu, CudaCalls.__hgeu2, CudaCalls.__hgeu2_mask, CudaCalls.__hbgeu2);
            }
        }
    }

    [Fact]
    public void AllTwelveBFloat16ComparisonFamiliesMatchFloatSemantics()
    {
        ushort[] samples = [0xFF80, 0xC000, 0x8001, 0x8000, 0x0000, 0x0001, 0x3F80, 0x4000, 0x7F80, 0x7FC0, 0x7F81];
        foreach (var ab in samples)
        {
            foreach (var bb in samples)
            {
                var a = B(ab);
                var b = B(bb);
                var af = a.ToSingle();
                var bf = b.ToSingle();
                var nan = float.IsNaN(af) || float.IsNaN(bf);

                AssertBFloat16Predicate(a, b, nan ? false : af == bf, nan ? false : bf == af, CudaCalls.__heq, CudaCalls.__heq2, CudaCalls.__heq2_mask, CudaCalls.__hbeq2);
                AssertBFloat16Predicate(a, b, nan ? false : af != bf, nan ? false : bf != af, CudaCalls.__hne, CudaCalls.__hne2, CudaCalls.__hne2_mask, CudaCalls.__hbne2);
                AssertBFloat16Predicate(a, b, nan ? false : af < bf, nan ? false : bf < af, CudaCalls.__hlt, CudaCalls.__hlt2, CudaCalls.__hlt2_mask, CudaCalls.__hblt2);
                AssertBFloat16Predicate(a, b, nan ? false : af <= bf, nan ? false : bf <= af, CudaCalls.__hle, CudaCalls.__hle2, CudaCalls.__hle2_mask, CudaCalls.__hble2);
                AssertBFloat16Predicate(a, b, nan ? false : af > bf, nan ? false : bf > af, CudaCalls.__hgt, CudaCalls.__hgt2, CudaCalls.__hgt2_mask, CudaCalls.__hbgt2);
                AssertBFloat16Predicate(a, b, nan ? false : af >= bf, nan ? false : bf >= af, CudaCalls.__hge, CudaCalls.__hge2, CudaCalls.__hge2_mask, CudaCalls.__hbge2);

                AssertBFloat16Predicate(a, b, nan || af == bf, nan || bf == af, CudaCalls.__hequ, CudaCalls.__hequ2, CudaCalls.__hequ2_mask, CudaCalls.__hbequ2);
                AssertBFloat16Predicate(a, b, nan || af != bf, nan || bf != af, CudaCalls.__hneu, CudaCalls.__hneu2, CudaCalls.__hneu2_mask, CudaCalls.__hbneu2);
                AssertBFloat16Predicate(a, b, nan || af < bf, nan || bf < af, CudaCalls.__hltu, CudaCalls.__hltu2, CudaCalls.__hltu2_mask, CudaCalls.__hbltu2);
                AssertBFloat16Predicate(a, b, nan || af <= bf, nan || bf <= af, CudaCalls.__hleu, CudaCalls.__hleu2, CudaCalls.__hleu2_mask, CudaCalls.__hbleu2);
                AssertBFloat16Predicate(a, b, nan || af > bf, nan || bf > af, CudaCalls.__hgtu, CudaCalls.__hgtu2, CudaCalls.__hgtu2_mask, CudaCalls.__hbgtu2);
                AssertBFloat16Predicate(a, b, nan || af >= bf, nan || bf >= af, CudaCalls.__hgeu, CudaCalls.__hgeu2, CudaCalls.__hgeu2_mask, CudaCalls.__hbgeu2);
            }
        }
    }

    private static void AssertHalfPredicate(
        Half a,
        Half b,
        bool expected,
        bool swappedExpected,
        Func<Half, Half, bool> scalar,
        Func<Half2, Half2, Half2> pair,
        Func<Half2, Half2, uint> mask,
        Func<Half2, Half2, bool> both)
    {
        Assert.Equal(expected, scalar(a, b));
        var p = pair(new Half2(a, b), new Half2(b, a));
        Assert.Equal(expected ? (ushort)0x3C00 : (ushort)0x0000, HB(p.x));
        Assert.Equal(swappedExpected ? (ushort)0x3C00 : (ushort)0x0000, HB(p.y));
        var expectedMask = (expected ? 0x0000FFFFu : 0u) | (swappedExpected ? 0xFFFF0000u : 0u);
        Assert.Equal(expectedMask, mask(new Half2(a, b), new Half2(b, a)));
        Assert.Equal(expected && swappedExpected, both(new Half2(a, b), new Half2(b, a)));
    }

    private static void AssertBFloat16Predicate(
        BFloat16 a,
        BFloat16 b,
        bool expected,
        bool swappedExpected,
        Func<BFloat16, BFloat16, bool> scalar,
        Func<BFloat16x2, BFloat16x2, BFloat16x2> pair,
        Func<BFloat16x2, BFloat16x2, uint> mask,
        Func<BFloat16x2, BFloat16x2, bool> both)
    {
        Assert.Equal(expected, scalar(a, b));
        var p = pair(new BFloat16x2(a, b), new BFloat16x2(b, a));
        Assert.Equal(expected ? (ushort)0x3F80 : (ushort)0x0000, p.x.Bits);
        Assert.Equal(swappedExpected ? (ushort)0x3F80 : (ushort)0x0000, p.y.Bits);
        var expectedMask = (expected ? 0x0000FFFFu : 0u) | (swappedExpected ? 0xFFFF0000u : 0u);
        Assert.Equal(expectedMask, mask(new BFloat16x2(a, b), new BFloat16x2(b, a)));
        Assert.Equal(expected && swappedExpected, both(new BFloat16x2(a, b), new BFloat16x2(b, a)));
    }
}
