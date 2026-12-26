using System.Numerics;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>The integer calls against their definitions, worked out in BigInteger and bit by bit.</summary>
public sealed class IntegerTests
{
    private static readonly bool HasWideCLong = !OperatingSystem.IsWindows() && Environment.Is64BitProcess;

    [Fact]
    public void BitReversalMovesBitNToTheOppositeEnd()
    {
        Assert.Equal(0x80000000U, CudaCalls.__brev(1));
        Assert.Equal(0x1E6A2C48U, CudaCalls.__brev(0x12345678));
        Assert.Equal(0x8000000000000000UL, CudaCalls.__brevll(1));
        foreach (var x in Inputs.Values32)
        {
            Assert.Equal((uint)Reverse(x, 32), CudaCalls.__brev(x));
        }

        foreach (var x in Inputs.Values64)
        {
            Assert.Equal(Reverse(x, 64), CudaCalls.__brevll(x));
        }
    }

    [Fact]
    public void BytePermutationPicksFromTheEightBytes()
    {
        Assert.Equal(0x77665544U, CudaCalls.__byte_perm(0x33221100, 0x77665544, 0x7654));
        Assert.Equal(0x00112233U, CudaCalls.__byte_perm(0x33221100, 0x77665544, 0x0123));
        foreach (var random in Inputs.Random(3, 5000))
        {
            var (x, y, s) = ((uint)random, (uint)(random >> 32), (uint)(random >> 17));
            byte[] bytes = [.. BitConverter.GetBytes(x), .. BitConverter.GetBytes(y)];
            var expected = 0U;
            for (var i = 0; i < 4; i++)
            {
                expected += (uint)bytes[(s >> (4 * i)) % 8] << (8 * i);
            }

            Assert.Equal(expected, CudaCalls.__byte_perm(x, y, s));
        }
    }

    [Fact]
    public void ZeroCountsFindPositionsAndPopulation()
    {
        Assert.Equal((32, 64, 0, 0), (CudaCalls.__clz(0), CudaCalls.__clzll(0), CudaCalls.__ffs(0), CudaCalls.__ffsll(0)));
        Assert.Equal((0, 0, 32, 64), (CudaCalls.__clz(-1), CudaCalls.__clzll(-1), CudaCalls.__ffs(int.MinValue), CudaCalls.__ffsll(long.MinValue)));
        foreach (var x in Inputs.Values32)
        {
            var bits = Bits(x, 32);
            Assert.Equal(31 - bits.LastIndexOf(true), CudaCalls.__clz((int)x));
            Assert.Equal(bits.IndexOf(true) + 1, CudaCalls.__ffs((int)x));
            Assert.Equal(bits.Count(bit => bit), CudaCalls.__popc(x));
        }

        foreach (var x in Inputs.Values64)
        {
            var bits = Bits(x, 64);
            Assert.Equal(63 - bits.LastIndexOf(true), CudaCalls.__clzll((long)x));
            Assert.Equal(bits.IndexOf(true) + 1, CudaCalls.__ffsll((long)x));
            Assert.Equal(bits.Count(bit => bit), CudaCalls.__popcll(x));
        }
    }

    [Fact]
    public void NthSetBitIsSearchedFromTheBaseBit()
    {
        // The examples of the PTX ISA.
        Assert.Equal(3U, CudaCalls.__fns(0xAAAAAAAA, 3, 1));
        Assert.Equal(3U, CudaCalls.__fns(0xAAAAAAAA, 3, -1));
        Assert.Equal(3U, CudaCalls.__fns(0xAAAAAAAA, 2, 1));
        Assert.Equal(1U, CudaCalls.__fns(0xAAAAAAAA, 2, -1));
        int[] offsets = [int.MinValue, int.MinValue + 1, -33, -32, -31, -3, -2, -1, 0, 1, 2, 3, 31, 32, 33, int.MaxValue];
        foreach (var mask in Inputs.Values32)
        {
            var bits = Bits(mask, 32);
            for (var start = 0; start < 32; start++)
            {
                var upwards = Enumerable.Range(start, 32 - start).Where(i => bits[i]).ToArray();
                var downwards = Enumerable.Range(0, start + 1).Reverse().Where(i => bits[i]).ToArray();
                foreach (var offset in offsets)
                {
                    var found = offset > 0 ? upwards : downwards;
                    var index = offset == 0 ? 0 : Math.Abs((long)offset) - 1;
                    var expected = offset == 0
                        ? (bits[start] ? (uint)start : uint.MaxValue)
                        : (index < found.Length ? (uint)found[(int)index] : uint.MaxValue);

                    Assert.Equal(expected, CudaCalls.__fns(mask, (uint)start, offset));
                }
            }
        }
    }

    [Fact]
    public void FunnelShiftsWrapOrClampTheShift()
    {
        uint[] shifts = [.. Enumerable.Range(0, 70).Select(i => (uint)i), 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF];
        foreach (var random in Inputs.Random(4, 500).Append(0UL).Append(ulong.MaxValue).Append(0x8000000000000001))
        {
            var (lo, hi) = ((uint)random, (uint)(random >> 32));
            BigInteger joined = random;
            foreach (var shift in shifts)
            {
                var wrapped = (int)(shift % 32);
                var clamped = (int)BigInteger.Min(shift, 32);
                Assert.Equal(Low32((joined << wrapped) >> 32), CudaCalls.__funnelshift_l(lo, hi, shift));
                Assert.Equal(Low32((joined << clamped) >> 32), CudaCalls.__funnelshift_lc(lo, hi, shift));
                Assert.Equal(Low32(joined >> wrapped), CudaCalls.__funnelshift_r(lo, hi, shift));
                Assert.Equal(Low32(joined >> clamped), CudaCalls.__funnelshift_rc(lo, hi, shift));
            }
        }
    }

    [Fact]
    public void HalvesAveragesAndHighProductsDoNotOverflow()
    {
        foreach (var a in Inputs.Values32)
        {
            foreach (var b in Inputs.Values32)
            {
                BigInteger ua = a, ub = b, sa = (int)a, sb = (int)b;
                Assert.Equal((int)((sa + sb) >> 1), CudaCalls.__hadd((int)a, (int)b));
                Assert.Equal((int)((sa + sb + 1) >> 1), CudaCalls.__rhadd((int)a, (int)b));
                Assert.Equal((uint)((ua + ub) >> 1), CudaCalls.__uhadd(a, b));
                Assert.Equal((uint)((ua + ub + 1) >> 1), CudaCalls.__urhadd(a, b));
                Assert.Equal((int)((sa * sb) >> 32), CudaCalls.__mulhi((int)a, (int)b));
                Assert.Equal((uint)((ua * ub) >> 32), CudaCalls.__umulhi(a, b));
                Assert.Equal(Low32(Signed24(a) * Signed24(b)), (uint)CudaCalls.__mul24((int)a, (int)b));
                Assert.Equal(Low32((ua % 0x1000000) * (ub % 0x1000000)), CudaCalls.__umul24(a, b));
            }
        }

        foreach (var a in Inputs.Values64)
        {
            foreach (var b in Inputs.Values64)
            {
                Assert.Equal((long)(((BigInteger)(long)a * (long)b) >> 64), CudaCalls.__mul64hi((long)a, (long)b));
                Assert.Equal((ulong)(((BigInteger)a * b) >> 64), CudaCalls.__umul64hi(a, b));
            }
        }
    }

    [Fact]
    public void TwentyFourBitProductReadsBit23AsTheSign()
    {
        Assert.Equal(-2, CudaCalls.__mul24(0xFFFFFF, 2));
        Assert.Equal(0x01FFFFFEU, CudaCalls.__umul24(0xFFFFFF, 2));
        Assert.Equal(6, CudaCalls.__mul24(unchecked((int)0xAB000002), 3));
    }

    [Fact]
    public void SumsOfAbsoluteDifferencesWrapAt32Bits()
    {
        Assert.Equal(uint.MaxValue, CudaCalls.__sad(int.MinValue, int.MaxValue, 0));
        Assert.Equal(0U, CudaCalls.__usad(0, uint.MaxValue, 1));
        foreach (var a in Inputs.Values32)
        {
            foreach (var b in Inputs.Values32)
            {
                foreach (var c in Inputs.Edges32)
                {
                    Assert.Equal(Low32(BigInteger.Abs((BigInteger)(int)a - (int)b) + c), CudaCalls.__sad((int)a, (int)b, c));
                    Assert.Equal(Low32(BigInteger.Abs((BigInteger)a - b) + c), CudaCalls.__usad(a, b, c));
                }
            }
        }
    }

    [Fact]
    public void DotProductsAccumulatePackedParts()
    {
        Assert.Equal(1 + (2 * 5) + (3 * 6), CudaCalls.__dp2a_lo(0x00030002, 0x08070605, 1));
        Assert.Equal(1 + (2 * 7) + (3 * 8), CudaCalls.__dp2a_hi(0x00030002, 0x08070605, 1));
        Assert.Equal(1 + (2 * 5) + (3 * 6) + (4 * 7) + (5 * 8), CudaCalls.__dp4a(0x05040302, 0x08070605, 1));
        foreach (var random in Inputs.Random(5, 10000).Append(ulong.MaxValue).Append(0x8000800080808080))
        {
            var (a, b) = ((uint)random, (uint)(random >> 32));
            foreach (var c in (uint[])[0, 0x7FFFFFFF, 0xFFFFFFFF])
            {
                Assert.Equal(Low32((int)c + Dot(a, b, 16, 0, 2, signed: true)), (uint)CudaCalls.__dp2a_lo((int)a, (int)b, (int)c));
                Assert.Equal(Low32((int)c + Dot(a, b, 16, 2, 2, signed: true)), (uint)CudaCalls.__dp2a_hi((int)a, (int)b, (int)c));
                Assert.Equal(Low32(c + Dot(a, b, 16, 0, 2, signed: false)), CudaCalls.__dp2a_lo(a, b, c));
                Assert.Equal(Low32(c + Dot(a, b, 16, 2, 2, signed: false)), CudaCalls.__dp2a_hi(a, b, c));
                Assert.Equal(Low32((int)c + Dot(a, b, 8, 0, 4, signed: true)), (uint)CudaCalls.__dp4a((int)a, (int)b, (int)c));
                Assert.Equal(Low32(c + Dot(a, b, 8, 0, 4, signed: false)), CudaCalls.__dp4a(a, b, c));
            }
        }
    }

    [Fact]
    public void DotProductsOfVectorsTakeTheSameParts()
    {
        var bytes = CudaCalls.make_char4(5, 6, 7, 8);
        var halves = CudaCalls.make_short2(2, -3);
        Assert.Equal(1 + (2 * 5) - (3 * 6), CudaCalls.__dp2a_lo(halves, bytes, 1));
        Assert.Equal(1 + (2 * 7) - (3 * 8), CudaCalls.__dp2a_hi(halves, bytes, 1));
        foreach (var random in Inputs.Random(6, 5000).Append(ulong.MaxValue).Append(0x8000800080808080))
        {
            var (a, b) = ((uint)random, (uint)(random >> 32));
            var signedA = CudaCalls.make_short2((short)a, (short)(a >> 16));
            var unsignedA = CudaCalls.make_ushort2((ushort)a, (ushort)(a >> 16));
            var signed4 = CudaCalls.make_char4((sbyte)a, (sbyte)(a >> 8), (sbyte)(a >> 16), (sbyte)(a >> 24));
            var unsigned4 = CudaCalls.make_uchar4((byte)a, (byte)(a >> 8), (byte)(a >> 16), (byte)(a >> 24));
            var signedB = CudaCalls.make_char4((sbyte)b, (sbyte)(b >> 8), (sbyte)(b >> 16), (sbyte)(b >> 24));
            var unsignedB = CudaCalls.make_uchar4((byte)b, (byte)(b >> 8), (byte)(b >> 16), (byte)(b >> 24));
            foreach (var c in (uint[])[0, 0x7FFFFFFF, 0xFFFFFFFF])
            {
                Assert.Equal(CudaCalls.__dp2a_lo((int)a, (int)b, (int)c), CudaCalls.__dp2a_lo(signedA, signedB, (int)c));
                Assert.Equal(CudaCalls.__dp2a_hi((int)a, (int)b, (int)c), CudaCalls.__dp2a_hi(signedA, signedB, (int)c));
                Assert.Equal(CudaCalls.__dp2a_lo(a, b, c), CudaCalls.__dp2a_lo(unsignedA, unsignedB, c));
                Assert.Equal(CudaCalls.__dp2a_hi(a, b, c), CudaCalls.__dp2a_hi(unsignedA, unsignedB, c));
                Assert.Equal(CudaCalls.__dp4a((int)a, (int)b, (int)c), CudaCalls.__dp4a(signed4, signedB, (int)c));
                Assert.Equal(CudaCalls.__dp4a(a, b, c), CudaCalls.__dp4a(unsigned4, unsignedB, c));
            }
        }
    }

    [Fact]
    public void ByteSwapsReverseTheBytes()
    {
        Assert.Equal((ushort)0x3412, CudaCalls.__nv_bswap16(0x1234));
        Assert.Equal(0x78563412U, CudaCalls.__nv_bswap32(0x12345678));
        Assert.Equal(0xEFCDAB8967452301UL, CudaCalls.__nv_bswap64(0x0123456789ABCDEF));
    }

    [Fact]
    public void AbsoluteValues()
    {
        foreach (var x in Inputs.Values32.Select(x => (int)x).Where(x => x != int.MinValue))
        {
            Assert.Equal((int)BigInteger.Abs(x), CudaCalls.abs(x));
        }

        foreach (var x in Inputs.Values64.Select(x => (long)x).Where(x => x != long.MinValue))
        {
            Assert.Equal((long)BigInteger.Abs(x), CudaCalls.abs(x));
            Assert.Equal((long)BigInteger.Abs(x), CudaCalls.llabs(x));
        }

        long[] longValues = HasWideCLong
            ? [.. Inputs.Values64.Select(x => (long)x).Where(x => x != long.MinValue), -5_000_000_000L, 5_000_000_000L]
            : [.. Inputs.Values32.Select(x => (long)(int)x).Where(x => x != int.MinValue)];
        foreach (var x in longValues)
        {
            var value = ToCLong(x);
            var expected = ToCLong(Math.Abs(x));
            Assert.Equal(expected, CudaCalls.abs(value));
            Assert.Equal(expected, CudaCalls.labs(value));
        }
    }

    [Fact]
    public void SmallerAndLargerConvertTheSignedSideToUnsignedAsCDoes()
    {
        Assert.Equal(1U, CudaCalls.min(1U, -1));
        Assert.Equal(uint.MaxValue, CudaCalls.max(-1, 1U));
        Assert.Equal(1UL, CudaCalls.min(1UL, -1L));
        Assert.Equal(ulong.MaxValue, CudaCalls.max(-1L, 1UL));
        foreach (var a in Inputs.Values32)
        {
            foreach (var b in Inputs.Values32)
            {
                var (low, high) = (Math.Min(a, b), Math.Max(a, b));
                var (signedLow, signedHigh) = (Math.Min((int)a, (int)b), Math.Max((int)a, (int)b));
                Assert.Equal((signedLow, signedHigh), (CudaCalls.min((int)a, (int)b), CudaCalls.max((int)a, (int)b)));
                Assert.Equal((low, high), (CudaCalls.min(a, b), CudaCalls.max(a, b)));
                Assert.Equal((low, high), (CudaCalls.umin(a, b), CudaCalls.umax(a, b)));
                Assert.Equal((low, high), (CudaCalls.min(a, (int)b), CudaCalls.max(a, (int)b)));
                Assert.Equal((low, high), (CudaCalls.min((int)a, b), CudaCalls.max((int)a, b)));
            }
        }

        foreach (var a in Inputs.Values64)
        {
            foreach (var b in Inputs.Values64)
            {
                var (low, high) = (Math.Min(a, b), Math.Max(a, b));
                var (x, y) = ((long)a, (long)b);
                var (signedLow, signedHigh) = (Math.Min(x, y), Math.Max(x, y));
                Assert.Equal((signedLow, signedHigh), (CudaCalls.min(x, y), CudaCalls.max(x, y)));
                Assert.Equal((signedLow, signedHigh), (CudaCalls.llmin(x, y), CudaCalls.llmax(x, y)));
                Assert.Equal((low, high), (CudaCalls.min(a, b), CudaCalls.max(a, b)));
                Assert.Equal((low, high), (CudaCalls.ullmin(a, b), CudaCalls.ullmax(a, b)));
                Assert.Equal((low, high), (CudaCalls.min(a, y), CudaCalls.max(a, y)));
                Assert.Equal((low, high), (CudaCalls.min(x, b), CudaCalls.max(x, b)));
            }
        }
    }

    [Fact]
    public void SmallerAndLargerForCLongAndCULong()
    {
        var maxUnsigned = OperatingSystem.IsWindows() ? new CULong(uint.MaxValue) : new CULong(nuint.MaxValue);
        Assert.Equal(new CULong(1U), CudaCalls.min(new CLong(-1), new CULong(1U)));
        Assert.Equal(new CULong(1U), CudaCalls.min(new CULong(1U), new CLong(-1)));
        Assert.Equal(maxUnsigned, CudaCalls.max(new CLong(-1), new CULong(1U)));
        Assert.Equal(maxUnsigned, CudaCalls.max(new CULong(1U), new CLong(-1)));

        ulong[] values = HasWideCLong
            ? [.. Inputs.Values64, unchecked((ulong)-5_000_000_000L), 5_000_000_000UL]
            : [.. Inputs.Values32.Select(x => (ulong)x)];
        foreach (var a in values)
        {
            foreach (var b in values)
            {
                var (low, high) = (Math.Min(a, b), Math.Max(a, b));
                var (sa, sb) = HasWideCLong ? ((long)a, (long)b) : ((long)(int)a, (long)(int)b);
                var (signedLow, signedHigh) = (Math.Min(sa, sb), Math.Max(sa, sb));
                var (cla, clb) = (ToCLong(sa), ToCLong(sb));
                var (cula, culb) = (ToCULong(a), ToCULong(b));
                Assert.Equal((ToCLong(signedLow), ToCLong(signedHigh)), (CudaCalls.min(cla, clb), CudaCalls.max(cla, clb)));
                Assert.Equal((ToCULong(low), ToCULong(high)), (CudaCalls.min(cula, culb), CudaCalls.max(cula, culb)));
                Assert.Equal((ToCULong(low), ToCULong(high)), (CudaCalls.min(cla, culb), CudaCalls.max(cla, culb)));
                Assert.Equal((ToCULong(low), ToCULong(high)), (CudaCalls.min(cula, clb), CudaCalls.max(cula, clb)));
            }
        }
    }

    private static CLong ToCLong(long value) =>
        OperatingSystem.IsWindows() ? new CLong((int)value) : new CLong((nint)value);

    private static CULong ToCULong(ulong value) =>
        OperatingSystem.IsWindows() ? new CULong((uint)value) : new CULong((nuint)value);

    private static List<bool> Bits(ulong x, int width) =>
        [.. Enumerable.Range(0, width).Select(i => ((x >> i) & 1) == 1)];

    private static ulong Reverse(ulong x, int width)
    {
        var bits = Bits(x, width);
        return Enumerable.Range(0, width).Where(i => bits[width - 1 - i]).Aggregate(0UL, (sum, i) => sum | (1UL << i));
    }

    private static uint Low32(BigInteger value) => (uint)(value & uint.MaxValue);

    private static BigInteger Signed24(uint x)
    {
        BigInteger low = x % 0x1000000;
        return low >= 0x800000 ? low - 0x1000000 : low;
    }

    // The sum of the products of part i of a (width bits) with byte first + i of b.
    private static BigInteger Dot(uint a, uint b, int width, int first, int count, bool signed)
    {
        BigInteger Part(uint x, int index, int size)
        {
            BigInteger part = (x >> (index * size)) % (1U << size);
            return signed && part >= (1 << (size - 1)) ? part - (1 << size) : part;
        }

        return Enumerable.Range(0, count).Aggregate(BigInteger.Zero, (sum, i) => sum + (Part(a, i, width) * Part(b, first + i, 8)));
    }
}
