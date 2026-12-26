using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>The packed SIMD intrinsics against the documented examples, edge values, and independent lane arithmetic.</summary>
public sealed class SimdTests
{
    private static readonly ushort[] LaneEdges2 = [0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFF];
    private static readonly byte[] LaneEdges4 = [0x00, 0x01, 0x7F, 0x80, 0xFF];
    private static readonly uint[] EdgeWords2 = BuildEdgeWords2();
    private static readonly uint[] EdgeWords4 = BuildEdgeWords4();

    [Fact]
    public void DocumentedUnaryExamples()
    {
        Assert.Equal(0x80008000U, CudaCalls.__vabs2(0x80008000U));
        Assert.Equal(0x80808080U, CudaCalls.__vabs4(0x80808080U));
        Assert.Equal(0x7FFF7FFFU, CudaCalls.__vabsss2(0x80008000U));
        Assert.Equal(0x7F7F7F7FU, CudaCalls.__vabsss4(0x80808080U));
        Assert.Equal(0x80008000U, CudaCalls.__vneg2(0x80008000U));
        Assert.Equal(0x80808080U, CudaCalls.__vneg4(0x80808080U));
        Assert.Equal(0x7FFF7FFFU, CudaCalls.__vnegss2(0x80008000U));
        Assert.Equal(0x7F7F7F7FU, CudaCalls.__vnegss4(0x80808080U));
    }

    [Fact]
    public void DocumentedMaskComparisonExamples()
    {
        Assert.Equal(0xFFFF0000U, CudaCalls.__vcmpeq2(0x12345678U, 0x1234ABCDU));
        Assert.Equal(0x0000FF00U, CudaCalls.__vcmpeq4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x0000FFFFU, CudaCalls.__vcmpges2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00FFFFFFU, CudaCalls.__vcmpges4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0xFFFF0000U, CudaCalls.__vcmpgeu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0xFF00FFFFU, CudaCalls.__vcmpgeu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x0000FFFFU, CudaCalls.__vcmpgts2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00FF00FFU, CudaCalls.__vcmpgts4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0xFFFF0000U, CudaCalls.__vcmpgtu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0xFF0000FFU, CudaCalls.__vcmpgtu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0xFFFF0000U, CudaCalls.__vcmples2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0xFF00FF00U, CudaCalls.__vcmples4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x0000FFFFU, CudaCalls.__vcmpleu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00FFFF00U, CudaCalls.__vcmpleu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0xFFFF0000U, CudaCalls.__vcmplts2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0xFF000000U, CudaCalls.__vcmplts4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x0000FFFFU, CudaCalls.__vcmpltu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00FF0000U, CudaCalls.__vcmpltu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x0000FFFFU, CudaCalls.__vcmpne2(0x12345678U, 0x1234ABCDU));
        Assert.Equal(0xFFFF00FFU, CudaCalls.__vcmpne4(0x807F3302U, 0x7F803301U));
    }

    [Fact]
    public void DocumentedSetComparisonExamples()
    {
        Assert.Equal(0x00010000U, CudaCalls.__vseteq2(0x12345678U, 0x1234ABCDU));
        Assert.Equal(0x00000100U, CudaCalls.__vseteq4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00000001U, CudaCalls.__vsetges2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00010101U, CudaCalls.__vsetges4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00010000U, CudaCalls.__vsetgeu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x01000101U, CudaCalls.__vsetgeu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00000001U, CudaCalls.__vsetgts2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00010001U, CudaCalls.__vsetgts4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00010000U, CudaCalls.__vsetgtu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x01000001U, CudaCalls.__vsetgtu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00010000U, CudaCalls.__vsetles2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x01000100U, CudaCalls.__vsetles4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00000001U, CudaCalls.__vsetleu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00010100U, CudaCalls.__vsetleu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00010000U, CudaCalls.__vsetlts2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x01000000U, CudaCalls.__vsetlts4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00000001U, CudaCalls.__vsetltu2(0x80007FFFU, 0x7FFF8000U));
        Assert.Equal(0x00010000U, CudaCalls.__vsetltu4(0x807F3302U, 0x7F803301U));
        Assert.Equal(0x00000001U, CudaCalls.__vsetne2(0x12345678U, 0x1234ABCDU));
        Assert.Equal(0x01010001U, CudaCalls.__vsetne4(0x807F3302U, 0x7F803301U));
    }

    [Fact]
    public void SignedAverageRoundingAndAbsDiffEdges()
    {
        Assert.Equal(0xFFFF0001U, CudaCalls.__vavgs2(0xFFFF0001U, 0x00000000U));
        Assert.Equal(0xFFFE0002U, CudaCalls.__vavgs2(0xFFFF0001U, 0xFFFE0002U));
        Assert.Equal(0x8000FFFFU, CudaCalls.__vavgs2(0x80008000U, 0x80017FFFU));
        Assert.Equal(0x80007FFFU, CudaCalls.__vavgs2(0x80007FFFU, 0x80007FFFU));
        Assert.Equal(0xFFFE0102U, CudaCalls.__vavgs4(0xFFFE0102U, 0x00FF0001U));
        Assert.Equal(0x80FF0000U, CudaCalls.__vavgs4(0x8080FF00U, 0x817F0100U));

        Assert.Equal(0x0000FFFFU, CudaCalls.__vabsdiffs2(0x00008000U, 0x00007FFFU));
        Assert.Equal(0xFFFFFFFFU, CudaCalls.__vabsdiffs2(0x80008000U, 0x7FFF7FFFU));
        Assert.Equal(0xFFFFFFFFU, CudaCalls.__vabsdiffs4(0x80808080U, 0x7F7F7F7FU));
        Assert.Equal(131070U, CudaCalls.__vsads2(0x80008000U, 0x7FFF7FFFU));
        Assert.Equal(1020U, CudaCalls.__vsads4(0x80808080U, 0x7F7F7F7FU));
        Assert.Equal(131070U, CudaCalls.__vsadu2(0x00000000U, 0xFFFFFFFFU));
        Assert.Equal(1020U, CudaCalls.__vsadu4(0x00000000U, 0xFFFFFFFFU));
    }

    [Fact]
    public void UnaryTwoAndFourWayOperations()
    {
        foreach (var a in EdgeWords2.Concat(Inputs.Random(40, 200).Select(static r => (uint)r)))
        {
            Check2(CudaCalls.__vabs2(a), a, 0, true, static (x, _) => x < 0 ? -x : x);
            Check2(CudaCalls.__vabsss2(a), a, 0, true, static (x, _) => Clamp(x < 0 ? -x : x, 0, short.MaxValue));
            Check2(CudaCalls.__vneg2(a), a, 0, true, static (x, _) => -x);
            Check2(CudaCalls.__vnegss2(a), a, 0, true, static (x, _) => Clamp(-x, short.MinValue, short.MaxValue));
        }

        foreach (var a in EdgeWords4.Concat(Inputs.Random(41, 200).Select(static r => (uint)r)))
        {
            Check4(CudaCalls.__vabs4(a), a, 0, true, static (x, _) => x < 0 ? -x : x);
            Check4(CudaCalls.__vabsss4(a), a, 0, true, static (x, _) => Clamp(x < 0 ? -x : x, 0, sbyte.MaxValue));
            Check4(CudaCalls.__vneg4(a), a, 0, true, static (x, _) => -x);
            Check4(CudaCalls.__vnegss4(a), a, 0, true, static (x, _) => Clamp(-x, sbyte.MinValue, sbyte.MaxValue));
        }
    }

    [Fact]
    public void ArithmeticAndAbsDiffTwoWayOperations()
    {
        foreach (var (a, b) in Pairs(EdgeWords2, 42))
        {
            Check2(CudaCalls.__vabsdiffs2(a, b), a, b, true, AbsDiff);
            Check2(CudaCalls.__vabsdiffu2(a, b), a, b, false, AbsDiff);
            CheckSum2(CudaCalls.__vsads2(a, b), a, b, true, AbsDiff);
            CheckSum2(CudaCalls.__vsadu2(a, b), a, b, false, AbsDiff);
            Check2(CudaCalls.__vadd2(a, b), a, b, false, static (x, y) => x + y);
            Check2(CudaCalls.__vaddss2(a, b), a, b, true, static (x, y) => Clamp(x + y, short.MinValue, short.MaxValue));
            Check2(CudaCalls.__vaddus2(a, b), a, b, false, static (x, y) => Clamp(x + y, 0, ushort.MaxValue));
            Check2(CudaCalls.__vsub2(a, b), a, b, false, static (x, y) => x - y);
            Check2(CudaCalls.__vsubss2(a, b), a, b, true, static (x, y) => Clamp(x - y, short.MinValue, short.MaxValue));
            Check2(CudaCalls.__vsubus2(a, b), a, b, false, static (x, y) => Clamp(x - y, 0, ushort.MaxValue));
            Check2(CudaCalls.__vavgs2(a, b), a, b, true, SignedAvg);
            Check2(CudaCalls.__vavgu2(a, b), a, b, false, static (x, y) => (x + y + 1) / 2);
            Check2(CudaCalls.__vhaddu2(a, b), a, b, false, static (x, y) => (x + y) / 2);
            Check2(CudaCalls.__vmaxs2(a, b), a, b, true, static (x, y) => x >= y ? x : y);
            Check2(CudaCalls.__vmaxu2(a, b), a, b, false, static (x, y) => x >= y ? x : y);
            Check2(CudaCalls.__vmins2(a, b), a, b, true, static (x, y) => x <= y ? x : y);
            Check2(CudaCalls.__vminu2(a, b), a, b, false, static (x, y) => x <= y ? x : y);
        }
    }

    [Fact]
    public void ArithmeticAndAbsDiffFourWayOperations()
    {
        foreach (var (a, b) in Pairs(EdgeWords4, 43))
        {
            Check4(CudaCalls.__vabsdiffs4(a, b), a, b, true, AbsDiff);
            Check4(CudaCalls.__vabsdiffu4(a, b), a, b, false, AbsDiff);
            CheckSum4(CudaCalls.__vsads4(a, b), a, b, true, AbsDiff);
            CheckSum4(CudaCalls.__vsadu4(a, b), a, b, false, AbsDiff);
            Check4(CudaCalls.__vadd4(a, b), a, b, false, static (x, y) => x + y);
            Check4(CudaCalls.__vaddss4(a, b), a, b, true, static (x, y) => Clamp(x + y, sbyte.MinValue, sbyte.MaxValue));
            Check4(CudaCalls.__vaddus4(a, b), a, b, false, static (x, y) => Clamp(x + y, 0, byte.MaxValue));
            Check4(CudaCalls.__vsub4(a, b), a, b, false, static (x, y) => x - y);
            Check4(CudaCalls.__vsubss4(a, b), a, b, true, static (x, y) => Clamp(x - y, sbyte.MinValue, sbyte.MaxValue));
            Check4(CudaCalls.__vsubus4(a, b), a, b, false, static (x, y) => Clamp(x - y, 0, byte.MaxValue));
            Check4(CudaCalls.__vavgs4(a, b), a, b, true, SignedAvg);
            Check4(CudaCalls.__vavgu4(a, b), a, b, false, static (x, y) => (x + y + 1) / 2);
            Check4(CudaCalls.__vhaddu4(a, b), a, b, false, static (x, y) => (x + y) / 2);
            Check4(CudaCalls.__vmaxs4(a, b), a, b, true, static (x, y) => x >= y ? x : y);
            Check4(CudaCalls.__vmaxu4(a, b), a, b, false, static (x, y) => x >= y ? x : y);
            Check4(CudaCalls.__vmins4(a, b), a, b, true, static (x, y) => x <= y ? x : y);
            Check4(CudaCalls.__vminu4(a, b), a, b, false, static (x, y) => x <= y ? x : y);
        }
    }

    [Fact]
    public void ComparisonTwoWayOperations()
    {
        foreach (var (a, b) in Pairs(EdgeWords2, 44))
        {
            Check2(CudaCalls.__vcmpeq2(a, b), a, b, false, static (x, y) => x == y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpne2(a, b), a, b, false, static (x, y) => x != y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpges2(a, b), a, b, true, static (x, y) => x >= y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpgeu2(a, b), a, b, false, static (x, y) => x >= y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpgts2(a, b), a, b, true, static (x, y) => x > y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpgtu2(a, b), a, b, false, static (x, y) => x > y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmples2(a, b), a, b, true, static (x, y) => x <= y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpleu2(a, b), a, b, false, static (x, y) => x <= y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmplts2(a, b), a, b, true, static (x, y) => x < y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vcmpltu2(a, b), a, b, false, static (x, y) => x < y ? ushort.MaxValue : 0);
            Check2(CudaCalls.__vseteq2(a, b), a, b, false, static (x, y) => x == y ? 1 : 0);
            Check2(CudaCalls.__vsetne2(a, b), a, b, false, static (x, y) => x != y ? 1 : 0);
            Check2(CudaCalls.__vsetges2(a, b), a, b, true, static (x, y) => x >= y ? 1 : 0);
            Check2(CudaCalls.__vsetgeu2(a, b), a, b, false, static (x, y) => x >= y ? 1 : 0);
            Check2(CudaCalls.__vsetgts2(a, b), a, b, true, static (x, y) => x > y ? 1 : 0);
            Check2(CudaCalls.__vsetgtu2(a, b), a, b, false, static (x, y) => x > y ? 1 : 0);
            Check2(CudaCalls.__vsetles2(a, b), a, b, true, static (x, y) => x <= y ? 1 : 0);
            Check2(CudaCalls.__vsetleu2(a, b), a, b, false, static (x, y) => x <= y ? 1 : 0);
            Check2(CudaCalls.__vsetlts2(a, b), a, b, true, static (x, y) => x < y ? 1 : 0);
            Check2(CudaCalls.__vsetltu2(a, b), a, b, false, static (x, y) => x < y ? 1 : 0);
        }
    }

    [Fact]
    public void ComparisonFourWayOperations()
    {
        foreach (var (a, b) in Pairs(EdgeWords4, 45))
        {
            Check4(CudaCalls.__vcmpeq4(a, b), a, b, false, static (x, y) => x == y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpne4(a, b), a, b, false, static (x, y) => x != y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpges4(a, b), a, b, true, static (x, y) => x >= y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpgeu4(a, b), a, b, false, static (x, y) => x >= y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpgts4(a, b), a, b, true, static (x, y) => x > y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpgtu4(a, b), a, b, false, static (x, y) => x > y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmples4(a, b), a, b, true, static (x, y) => x <= y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpleu4(a, b), a, b, false, static (x, y) => x <= y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmplts4(a, b), a, b, true, static (x, y) => x < y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vcmpltu4(a, b), a, b, false, static (x, y) => x < y ? byte.MaxValue : 0);
            Check4(CudaCalls.__vseteq4(a, b), a, b, false, static (x, y) => x == y ? 1 : 0);
            Check4(CudaCalls.__vsetne4(a, b), a, b, false, static (x, y) => x != y ? 1 : 0);
            Check4(CudaCalls.__vsetges4(a, b), a, b, true, static (x, y) => x >= y ? 1 : 0);
            Check4(CudaCalls.__vsetgeu4(a, b), a, b, false, static (x, y) => x >= y ? 1 : 0);
            Check4(CudaCalls.__vsetgts4(a, b), a, b, true, static (x, y) => x > y ? 1 : 0);
            Check4(CudaCalls.__vsetgtu4(a, b), a, b, false, static (x, y) => x > y ? 1 : 0);
            Check4(CudaCalls.__vsetles4(a, b), a, b, true, static (x, y) => x <= y ? 1 : 0);
            Check4(CudaCalls.__vsetleu4(a, b), a, b, false, static (x, y) => x <= y ? 1 : 0);
            Check4(CudaCalls.__vsetlts4(a, b), a, b, true, static (x, y) => x < y ? 1 : 0);
            Check4(CudaCalls.__vsetltu4(a, b), a, b, false, static (x, y) => x < y ? 1 : 0);
        }
    }

    private static uint[] BuildEdgeWords2()
    {
        var words = new uint[LaneEdges2.Length * LaneEdges2.Length];
        var index = 0;
        foreach (var hi in LaneEdges2)
        {
            foreach (var lo in LaneEdges2)
            {
                words[index++] = lo | ((uint)hi << 16);
            }
        }

        return words;
    }

    private static uint[] BuildEdgeWords4()
    {
        var words = new uint[LaneEdges4.Length * LaneEdges4.Length];
        var index = 0;
        for (var i = 0; i < LaneEdges4.Length; i++)
        {
            for (var j = 0; j < LaneEdges4.Length; j++)
            {
                var b0 = LaneEdges4[i];
                var b1 = LaneEdges4[(i + j) % LaneEdges4.Length];
                var b2 = LaneEdges4[(i + (2 * j)) % LaneEdges4.Length];
                var b3 = LaneEdges4[(i + (3 * j)) % LaneEdges4.Length];
                words[index++] = b0 | ((uint)b1 << 8) | ((uint)b2 << 16) | ((uint)b3 << 24);
            }
        }

        return words;
    }

    private static IEnumerable<(uint A, uint B)> Pairs(uint[] edges, ulong seed)
    {
        foreach (var a in edges)
        {
            foreach (var b in edges)
            {
                yield return (a, b);
            }
        }

        foreach (var random in Inputs.Random(seed, 500))
        {
            yield return ((uint)random, (uint)(random >> 32));
        }
    }

    private static void Check2(uint actual, uint a, uint b, bool signed, Func<long, long, long> op)
    {
        var lo = op(Lane2(a, 0, signed), Lane2(b, 0, signed));
        var hi = op(Lane2(a, 16, signed), Lane2(b, 16, signed));
        var expected = (ushort)lo | ((uint)(ushort)hi << 16);
        Assert.Equal(expected, actual);
    }

    private static void Check4(uint actual, uint a, uint b, bool signed, Func<long, long, long> op)
    {
        var expected = 0U;
        for (var lane = 0; lane < sizeof(uint); lane++)
        {
            var shift = lane * 8;
            var value = op(Lane4(a, shift, signed), Lane4(b, shift, signed));
            expected |= (uint)(byte)value << shift;
        }

        Assert.Equal(expected, actual);
    }

    private static void CheckSum2(uint actual, uint a, uint b, bool signed, Func<long, long, long> op)
    {
        var expected = (uint)(op(Lane2(a, 0, signed), Lane2(b, 0, signed))
            + op(Lane2(a, 16, signed), Lane2(b, 16, signed)));
        Assert.Equal(expected, actual);
    }

    private static void CheckSum4(uint actual, uint a, uint b, bool signed, Func<long, long, long> op)
    {
        var expected = 0L;
        for (var lane = 0; lane < sizeof(uint); lane++)
        {
            var shift = lane * 8;
            expected += op(Lane4(a, shift, signed), Lane4(b, shift, signed));
        }

        Assert.Equal((uint)expected, actual);
    }

    private static long Lane2(uint word, int shift, bool signed) =>
        signed ? (short)(word >> shift) : (ushort)(word >> shift);

    private static long Lane4(uint word, int shift, bool signed) =>
        signed ? (sbyte)(word >> shift) : (byte)(word >> shift);

    private static long AbsDiff(long x, long y) =>
        x >= y ? x - y : y - x;

    private static long Clamp(long value, long min, long max)
    {
        if (value < min)
        {
            return min;
        }

        if (value > max)
        {
            return max;
        }

        return value;
    }

    private static long SignedAvg(long x, long y)
    {
        var sum = x + y;
        return sum >= 0 ? (sum + 1) / 2 : (sum - 1) / 2;
    }
}
