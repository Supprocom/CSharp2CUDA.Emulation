using System.Numerics;
using System.Reflection;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatConversionTests
{
    private const uint AllHalfBitsCount = 65536;
    private static readonly (ushort Bits, int[] CharRz, int[] UCharRz, int[] Short, int[] UShort, int[] Int, uint[] UInt, long[] LL, ulong[] ULL)[] HalfIntRows =
    [
        (0x3E00, [1], [1], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2]),
        (0x4100, [2], [2], [2, 2, 2, 3], [2, 2, 2, 3], [2, 2, 2, 3], [2, 2, 2, 3], [2, 2, 2, 3], [2, 2, 2, 3]),
        (0xC100, [-2], [0], [-2, -2, -3, -2], [0, 0, 0, 0], [-2, -2, -3, -2], [0, 0, 0, 0], [-2, -2, -3, -2], [0, 0, 0, 0]),
        (0xBE00, [-1], [0], [-2, -1, -2, -1], [0, 0, 0, 0], [-2, -1, -2, -1], [0, 0, 0, 0], [-2, -1, -2, -1], [0, 0, 0, 0]),
        (0x7C00, [127], [255], [32767, 32767, 32767, 32767], [65535, 65535, 65535, 65535], [2147483647, 2147483647, 2147483647, 2147483647], [4294967295, 4294967295, 4294967295, 4294967295], [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807], [18446744073709551615, 18446744073709551615, 18446744073709551615, 18446744073709551615]),
        (0xFC00, [-128], [0], [-32768, -32768, -32768, -32768], [0, 0, 0, 0], [-2147483648, -2147483648, -2147483648, -2147483648], [0, 0, 0, 0], [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808], [0, 0, 0, 0]),
        (0x7E00, [0], [0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808], [9223372036854775808, 9223372036854775808, 9223372036854775808, 9223372036854775808]),
        (0x7BFF, [127], [255], [32767, 32767, 32767, 32767], [65504, 65504, 65504, 65504], [65504, 65504, 65504, 65504], [65504, 65504, 65504, 65504], [65504, 65504, 65504, 65504], [65504, 65504, 65504, 65504]),
    ];

    private static readonly (ushort Bits, int CharRz, int UCharRz, int[] Short, int[] UShort, int[] Int, uint[] UInt, long[] LL, ulong[] ULL)[] Bf16IntRows =
    [
        (0x3FC0, 1, 1, [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2], [2, 1, 1, 2]),
        (0xC020, -2, 0, [-2, -2, -3, -2], [0, 0, 0, 0], [-2, -2, -3, -2], [0, 0, 0, 0], [-2, -2, -3, -2], [0, 0, 0, 0]),
        (0x7F7F, 127, 255, [32767, 32767, 32767, 32767], [65535, 65535, 65535, 65535], [2147483647, 2147483647, 2147483647, 2147483647], [4294967295, 4294967295, 4294967295, 4294967295], [9223372036854775807, 9223372036854775807, 9223372036854775807, 9223372036854775807], [18446744073709551615, 18446744073709551615, 18446744073709551615, 18446744073709551615]),
        (0xFF80, -128, 0, [-32768, -32768, -32768, -32768], [0, 0, 0, 0], [-2147483648, -2147483648, -2147483648, -2147483648], [0, 0, 0, 0], [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808], [0, 0, 0, 0]),
        (0x7FC0, 0, 0, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [-9223372036854775808, -9223372036854775808, -9223372036854775808, -9223372036854775808], [9223372036854775808, 9223372036854775808, 9223372036854775808, 9223372036854775808]),
    ];

    [Theory]
    [InlineData(0x3F801000u, (ushort)0x3C00, (ushort)0x3C00, (ushort)0x3C00, (ushort)0x3C01)]
    [InlineData(0x3F808000u, (ushort)0x3C04, (ushort)0x3C04, (ushort)0x3C04, (ushort)0x3C04)]
    [InlineData(0x33000000u, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000, (ushort)0x0001)]
    [InlineData(0x33000001u, (ushort)0x0001, (ushort)0x0000, (ushort)0x0000, (ushort)0x0001)]
    [InlineData(0x00000001u, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000, (ushort)0x0001)]
    [InlineData(0x80000001u, (ushort)0x8000, (ushort)0x8000, (ushort)0x8001, (ushort)0x8000)]
    [InlineData(0x477FF000u, (ushort)0x7C00, (ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7C00)]
    [InlineData(0x7F7FFFFFu, (ushort)0x7C00, (ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7C00)]
    [InlineData(0xFF7FFFFFu, (ushort)0xFC00, (ushort)0xFBFF, (ushort)0xFC00, (ushort)0xFBFF)]
    [InlineData(0x3F80FFFFu, (ushort)0x3C08, (ushort)0x3C07, (ushort)0x3C07, (ushort)0x3C08)]
    [InlineData(0x00000000u, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000)]
    [InlineData(0x80000000u, (ushort)0x8000, (ushort)0x8000, (ushort)0x8000, (ushort)0x8000)]
    [InlineData(0x7F800000u, (ushort)0x7C00, (ushort)0x7C00, (ushort)0x7C00, (ushort)0x7C00)]
    [InlineData(0xFF800000u, (ushort)0xFC00, (ushort)0xFC00, (ushort)0xFC00, (ushort)0xFC00)]
    public void FloatToHalfMatchesAllRows(uint bits, ushort rn, ushort rz, ushort rd, ushort ru)
    {
        var f = BitConverter.UInt32BitsToSingle(bits);
        Assert.Equal(rn, BitConverter.HalfToUInt16Bits(__float2half(f)));
        Assert.Equal(rn, BitConverter.HalfToUInt16Bits(__float2half_rn(f)));
        Assert.Equal(rz, BitConverter.HalfToUInt16Bits(__float2half_rz(f)));
        Assert.Equal(rd, BitConverter.HalfToUInt16Bits(__float2half_rd(f)));
        Assert.Equal(ru, BitConverter.HalfToUInt16Bits(__float2half_ru(f)));
    }

    [Theory]
    [InlineData(0x3F801000u, (ushort)0x3F80, (ushort)0x3F80, (ushort)0x3F80, (ushort)0x3F81)]
    [InlineData(0x3F808000u, (ushort)0x3F80, (ushort)0x3F80, (ushort)0x3F80, (ushort)0x3F81)]
    [InlineData(0x33000000u, (ushort)0x3300, (ushort)0x3300, (ushort)0x3300, (ushort)0x3300)]
    [InlineData(0x33000001u, (ushort)0x3300, (ushort)0x3300, (ushort)0x3300, (ushort)0x3301)]
    [InlineData(0x00000001u, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000, (ushort)0x0001)]
    [InlineData(0x80000001u, (ushort)0x8000, (ushort)0x8000, (ushort)0x8001, (ushort)0x8000)]
    [InlineData(0x477FF000u, (ushort)0x4780, (ushort)0x477F, (ushort)0x477F, (ushort)0x4780)]
    [InlineData(0x7F7FFFFFu, (ushort)0x7F80, (ushort)0x7F7F, (ushort)0x7F7F, (ushort)0x7F80)]
    [InlineData(0xFF7FFFFFu, (ushort)0xFF80, (ushort)0xFF7F, (ushort)0xFF80, (ushort)0xFF7F)]
    [InlineData(0x3F80FFFFu, (ushort)0x3F81, (ushort)0x3F80, (ushort)0x3F80, (ushort)0x3F81)]
    [InlineData(0x00000000u, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000, (ushort)0x0000)]
    [InlineData(0x80000000u, (ushort)0x8000, (ushort)0x8000, (ushort)0x8000, (ushort)0x8000)]
    [InlineData(0x7F800000u, (ushort)0x7F80, (ushort)0x7F80, (ushort)0x7F80, (ushort)0x7F80)]
    [InlineData(0xFF800000u, (ushort)0xFF80, (ushort)0xFF80, (ushort)0xFF80, (ushort)0xFF80)]
    public void FloatToBFloat16MatchesAllRows(uint bits, ushort rn, ushort rz, ushort rd, ushort ru)
    {
        var f = BitConverter.UInt32BitsToSingle(bits);
        Assert.Equal(rn, __bfloat16_as_ushort(__float2bfloat16(f)));
        Assert.Equal(rn, __bfloat16_as_ushort(__float2bfloat16_rn(f)));
        Assert.Equal(rz, __bfloat16_as_ushort(__float2bfloat16_rz(f)));
        Assert.Equal(rd, __bfloat16_as_ushort(__float2bfloat16_rd(f)));
        Assert.Equal(ru, __bfloat16_as_ushort(__float2bfloat16_ru(f)));
    }

    [Fact]
    public void DoubleAndNanInputsAvoidDoubleRoundingAndPreserveNan()
    {
        var dHalf = 1.0 + Math.ScaleB(1.0, -11) + Math.ScaleB(1.0, -40);
        Assert.Equal((ushort)0x3C01, BitConverter.HalfToUInt16Bits(__double2half(dHalf)));
        Assert.Equal((ushort)0x7C00, BitConverter.HalfToUInt16Bits(__double2half(double.PositiveInfinity)));
        Assert.Equal((ushort)0xFC00, BitConverter.HalfToUInt16Bits(__double2half(double.NegativeInfinity)));
        Assert.Equal((ushort)0x8000, BitConverter.HalfToUInt16Bits(__double2half(-0.0)));
        Assert.True(Half.IsNaN(__double2half(double.NaN)));

        var dBf = 1.0 + Math.ScaleB(1.0, -8) + Math.ScaleB(1.0, -40);
        Assert.Equal((ushort)0x3F81, __bfloat16_as_ushort(__double2bfloat16(dBf)));
        Assert.Equal((ushort)0x7F80, __bfloat16_as_ushort(__double2bfloat16(double.PositiveInfinity)));
        Assert.Equal((ushort)0xFF80, __bfloat16_as_ushort(__double2bfloat16(double.NegativeInfinity)));
        Assert.Equal((ushort)0x8000, __bfloat16_as_ushort(__double2bfloat16(-0.0)));
        Assert.True(float.IsNaN(__bfloat162float(__double2bfloat16(double.NaN))));

        var fNan = BitConverter.UInt32BitsToSingle(0x7FC01234u);
        Assert.True(Half.IsNaN(__float2half_rn(fNan)));
        Assert.True(Half.IsNaN(__float2half_rz(fNan)));
        Assert.True(Half.IsNaN(__float2half_rd(fNan)));
        Assert.True(Half.IsNaN(__float2half_ru(fNan)));
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16_rn(fNan))));
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16_rz(fNan))));
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16_rd(fNan))));
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16_ru(fNan))));
    }

    [Theory]
    [InlineData(2049, (ushort)0x6800, (ushort)0x6800, (ushort)0x6800, (ushort)0x6801)]
    [InlineData(2051, (ushort)0x6802, (ushort)0x6801, (ushort)0x6801, (ushort)0x6802)]
    [InlineData(65519, (ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7C00)]
    [InlineData(65520, (ushort)0x7C00, (ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7C00)]
    [InlineData(-65520, (ushort)0xFC00, (ushort)0xFBFF, (ushort)0xFC00, (ushort)0xFBFF)]
    [InlineData(16842753, (ushort)0x7C00, (ushort)0x7BFF, (ushort)0x7BFF, (ushort)0x7C00)]
    [InlineData(-16842753, (ushort)0xFC00, (ushort)0xFBFF, (ushort)0xFC00, (ushort)0xFBFF)]
    public void SignedIntegersToHalfMatchRows(int i, ushort rn, ushort rz, ushort rd, ushort ru)
    {
        Assert.Equal(rn, BitConverter.HalfToUInt16Bits(__int2half_rn(i)));
        Assert.Equal(rz, BitConverter.HalfToUInt16Bits(__int2half_rz(i)));
        Assert.Equal(rd, BitConverter.HalfToUInt16Bits(__int2half_rd(i)));
        Assert.Equal(ru, BitConverter.HalfToUInt16Bits(__int2half_ru(i)));
        Assert.Equal(rn, BitConverter.HalfToUInt16Bits(__ll2half_rn(i)));
        Assert.Equal(rz, BitConverter.HalfToUInt16Bits(__ll2half_rz(i)));
        Assert.Equal(rd, BitConverter.HalfToUInt16Bits(__ll2half_rd(i)));
        Assert.Equal(ru, BitConverter.HalfToUInt16Bits(__ll2half_ru(i)));
        if (i >= 0)
        {
            Assert.Equal(rn, BitConverter.HalfToUInt16Bits(__uint2half_rn((uint)i)));
            Assert.Equal(rz, BitConverter.HalfToUInt16Bits(__uint2half_rz((uint)i)));
            Assert.Equal(rd, BitConverter.HalfToUInt16Bits(__uint2half_rd((uint)i)));
            Assert.Equal(ru, BitConverter.HalfToUInt16Bits(__uint2half_ru((uint)i)));
            Assert.Equal(rn, BitConverter.HalfToUInt16Bits(__ull2half_rn((ulong)i)));
            Assert.Equal(rz, BitConverter.HalfToUInt16Bits(__ull2half_rz((ulong)i)));
            Assert.Equal(rd, BitConverter.HalfToUInt16Bits(__ull2half_rd((ulong)i)));
            Assert.Equal(ru, BitConverter.HalfToUInt16Bits(__ull2half_ru((ulong)i)));
        }
    }

    [Theory]
    [InlineData(2049, (ushort)0x4500, (ushort)0x4500, (ushort)0x4500, (ushort)0x4501)]
    [InlineData(2051, (ushort)0x4500, (ushort)0x4500, (ushort)0x4500, (ushort)0x4501)]
    [InlineData(65519, (ushort)0x4780, (ushort)0x477F, (ushort)0x477F, (ushort)0x4780)]
    [InlineData(65520, (ushort)0x4780, (ushort)0x477F, (ushort)0x477F, (ushort)0x4780)]
    [InlineData(-65520, (ushort)0xC780, (ushort)0xC77F, (ushort)0xC780, (ushort)0xC77F)]
    [InlineData(16842753, (ushort)0x4B81, (ushort)0x4B80, (ushort)0x4B80, (ushort)0x4B81)]
    [InlineData(-16842753, (ushort)0xCB81, (ushort)0xCB80, (ushort)0xCB81, (ushort)0xCB80)]
    public void SignedIntegersToBFloat16MatchRows(int i, ushort rn, ushort rz, ushort rd, ushort ru)
    {
        Assert.Equal(rn, __bfloat16_as_ushort(__int2bfloat16_rn(i)));
        Assert.Equal(rz, __bfloat16_as_ushort(__int2bfloat16_rz(i)));
        Assert.Equal(rd, __bfloat16_as_ushort(__int2bfloat16_rd(i)));
        Assert.Equal(ru, __bfloat16_as_ushort(__int2bfloat16_ru(i)));
        Assert.Equal(rn, __bfloat16_as_ushort(__ll2bfloat16_rn(i)));
        Assert.Equal(rz, __bfloat16_as_ushort(__ll2bfloat16_rz(i)));
        Assert.Equal(rd, __bfloat16_as_ushort(__ll2bfloat16_rd(i)));
        Assert.Equal(ru, __bfloat16_as_ushort(__ll2bfloat16_ru(i)));
        if (i >= 0)
        {
            Assert.Equal(rn, __bfloat16_as_ushort(__uint2bfloat16_rn((uint)i)));
            Assert.Equal(rz, __bfloat16_as_ushort(__uint2bfloat16_rz((uint)i)));
            Assert.Equal(rd, __bfloat16_as_ushort(__uint2bfloat16_rd((uint)i)));
            Assert.Equal(ru, __bfloat16_as_ushort(__uint2bfloat16_ru((uint)i)));
            Assert.Equal(rn, __bfloat16_as_ushort(__ull2bfloat16_rn((ulong)i)));
            Assert.Equal(rz, __bfloat16_as_ushort(__ull2bfloat16_rz((ulong)i)));
            Assert.Equal(rd, __bfloat16_as_ushort(__ull2bfloat16_rd((ulong)i)));
            Assert.Equal(ru, __bfloat16_as_ushort(__ull2bfloat16_ru((ulong)i)));
        }
    }

    [Fact]
    public void Extreme64BitIntegersAvoidFloatRounding()
    {
        Assert.Equal((ushort)0x7C00, __half_as_ushort(__ll2half_rn(long.MaxValue)));
        Assert.Equal((ushort)0x7BFF, __half_as_ushort(__ll2half_rz(long.MaxValue)));
        Assert.Equal((ushort)0x7BFF, __half_as_ushort(__ll2half_rd(long.MaxValue)));
        Assert.Equal((ushort)0x7C00, __half_as_ushort(__ll2half_ru(long.MaxValue)));
        Assert.Equal((ushort)0xFC00, __half_as_ushort(__ll2half_rn(long.MinValue)));
        Assert.Equal((ushort)0xFBFF, __half_as_ushort(__ll2half_rz(long.MinValue)));
        Assert.Equal((ushort)0xFC00, __half_as_ushort(__ll2half_rd(long.MinValue)));
        Assert.Equal((ushort)0xFBFF, __half_as_ushort(__ll2half_ru(long.MinValue)));
        Assert.Equal((ushort)0x7C00, __half_as_ushort(__ull2half_rn(ulong.MaxValue)));
        Assert.Equal((ushort)0x7BFF, __half_as_ushort(__ull2half_rz(ulong.MaxValue)));
        Assert.Equal((ushort)0x7BFF, __half_as_ushort(__ull2half_rd(ulong.MaxValue)));
        Assert.Equal((ushort)0x7C00, __half_as_ushort(__ull2half_ru(ulong.MaxValue)));

        Assert.Equal((ushort)0x5F00, __bfloat16_as_ushort(__ll2bfloat16_rn(long.MaxValue)));
        Assert.Equal((ushort)0x5EFF, __bfloat16_as_ushort(__ll2bfloat16_rz(long.MaxValue)));
        Assert.Equal((ushort)0x5EFF, __bfloat16_as_ushort(__ll2bfloat16_rd(long.MaxValue)));
        Assert.Equal((ushort)0x5F00, __bfloat16_as_ushort(__ll2bfloat16_ru(long.MaxValue)));
        Assert.Equal((ushort)0xDF00, __bfloat16_as_ushort(__ll2bfloat16_rn(long.MinValue)));
        Assert.Equal((ushort)0xDF00, __bfloat16_as_ushort(__ll2bfloat16_rz(long.MinValue)));
        Assert.Equal((ushort)0xDF00, __bfloat16_as_ushort(__ll2bfloat16_rd(long.MinValue)));
        Assert.Equal((ushort)0xDF00, __bfloat16_as_ushort(__ll2bfloat16_ru(long.MinValue)));
        Assert.Equal((ushort)0x5F80, __bfloat16_as_ushort(__ull2bfloat16_rn(ulong.MaxValue)));
        Assert.Equal((ushort)0x5F7F, __bfloat16_as_ushort(__ull2bfloat16_rz(ulong.MaxValue)));
        Assert.Equal((ushort)0x5F7F, __bfloat16_as_ushort(__ull2bfloat16_rd(ulong.MaxValue)));
        Assert.Equal((ushort)0x5F80, __bfloat16_as_ushort(__ull2bfloat16_ru(ulong.MaxValue)));
    }

    [Fact]
    public void HalfAndBFloat16ToIntegerRowsMatchExactly()
    {
        foreach (var row in HalfIntRows)
        {
            var h = __ushort_as_half(row.Bits);
            Assert.Equal((sbyte)row.CharRz[0], __half2char_rz(h));
            Assert.Equal((byte)row.UCharRz[0], __half2uchar_rz(h));
            Assert.Equal(row.Short, new int[] { __half2short_rn(h), __half2short_rz(h), __half2short_rd(h), __half2short_ru(h) });
            Assert.Equal(row.UShort, new int[] { __half2ushort_rn(h), __half2ushort_rz(h), __half2ushort_rd(h), __half2ushort_ru(h) });
            Assert.Equal(row.Int, new int[] { __half2int_rn(h), __half2int_rz(h), __half2int_rd(h), __half2int_ru(h) });
            Assert.Equal(row.UInt, new uint[] { __half2uint_rn(h), __half2uint_rz(h), __half2uint_rd(h), __half2uint_ru(h) });
            Assert.Equal(row.LL, new long[] { __half2ll_rn(h), __half2ll_rz(h), __half2ll_rd(h), __half2ll_ru(h) });
            Assert.Equal(row.ULL, new ulong[] { __half2ull_rn(h), __half2ull_rz(h), __half2ull_rd(h), __half2ull_ru(h) });
        }

        foreach (var row in Bf16IntRows)
        {
            var b = __ushort_as_bfloat16(row.Bits);
            Assert.Equal((sbyte)row.CharRz, __bfloat162char_rz(b));
            Assert.Equal((byte)row.UCharRz, __bfloat162uchar_rz(b));
            Assert.Equal(row.Short, new int[] { __bfloat162short_rn(b), __bfloat162short_rz(b), __bfloat162short_rd(b), __bfloat162short_ru(b) });
            Assert.Equal(row.UShort, new int[] { __bfloat162ushort_rn(b), __bfloat162ushort_rz(b), __bfloat162ushort_rd(b), __bfloat162ushort_ru(b) });
            Assert.Equal(row.Int, new int[] { __bfloat162int_rn(b), __bfloat162int_rz(b), __bfloat162int_rd(b), __bfloat162int_ru(b) });
            Assert.Equal(row.UInt, new uint[] { __bfloat162uint_rn(b), __bfloat162uint_rz(b), __bfloat162uint_rd(b), __bfloat162uint_ru(b) });
            Assert.Equal(row.LL, new long[] { __bfloat162ll_rn(b), __bfloat162ll_rz(b), __bfloat162ll_rd(b), __bfloat162ll_ru(b) });
            Assert.Equal(row.ULL, new ulong[] { __bfloat162ull_rn(b), __bfloat162ull_rz(b), __bfloat162ull_rd(b), __bfloat162ull_ru(b) });
        }
    }

    [Fact]
    public void PackingUnpackingAndBitReinterpretationPreserveBits()
    {
        var hNan = __ushort_as_half(0x7D01);
        var hNeg0 = __ushort_as_half(0x8000);
        var hOne = __ushort_as_half(0x3C00);
        var hTwo = __ushort_as_half(0x4000);

        Assert.Equal((ushort)0x7D01, __half_as_ushort(__short_as_half(unchecked((short)0x7D01))));
        Assert.Equal(unchecked((short)0x8000), __half_as_short(hNeg0));
        Assert.Equal((ushort)0x3C00, __half_as_ushort(__low2half(make_half2(hOne, hTwo))));
        Assert.Equal((ushort)0x4000, __half_as_ushort(__high2half(make_half2(hOne, hTwo))));

        var hp1 = __halves2half2(hNan, hNeg0);
        var hp2 = make_half2(hOne, hTwo);
        AssertPairBits((0x7D01, 0x7D01), __half2half2(hNan));
        AssertPairBits((0x7D01, 0x7D01), __low2half2(hp1));
        AssertPairBits((0x8000, 0x8000), __high2half2(hp1));
        AssertPairBits((0x7D01, 0x3C00), __lows2half2(hp1, hp2));
        AssertPairBits((0x8000, 0x4000), __highs2half2(hp1, hp2));
        AssertPairBits((0x8000, 0x7D01), __lowhigh2highlow(hp1));
        AssertPairBits((0x3C00, 0x3C00), __float2half2_rn(1.0f));
        AssertPairBits((0x3C00, 0x4000), __floats2half2_rn(1.0f, 2.0f));
        AssertPairBits((0x3C00, 0x4000), __float22half2_rn(new float2 { x = 1.0f, y = 2.0f }));
        Assert.Equal(0x80000000u, BitConverter.SingleToUInt32Bits(__high2float(hp1)));
        Assert.Equal(0x3F800000u, BitConverter.SingleToUInt32Bits(__low2float(hp2)));
        Assert.Equal(0x40000000u, BitConverter.SingleToUInt32Bits(__half22float2(hp2).y));

        AssertBFloat16Packing();
    }

    [Fact]
    public void All16BitPatternsRoundTripAndConvertToIntegers()
    {
        for (uint bits = 0; bits < AllHalfBitsCount; bits++)
        {
            var u = (ushort)bits;
            var h = __ushort_as_half(u);
            Assert.Equal(u, __half_as_ushort(h));
            Assert.Equal(unchecked((short)u), __half_as_short(h));
            Assert.Equal(u, __half_as_ushort(__short_as_half(unchecked((short)u))));
            VerifySmallFloatToInts(u, h);

            var b = __ushort_as_bfloat16(u);
            Assert.Equal(u, __bfloat16_as_ushort(b));
            Assert.Equal(unchecked((short)u), __bfloat16_as_short(b));
            Assert.Equal(u, __bfloat16_as_ushort(__short_as_bfloat16(unchecked((short)u))));
            VerifySmallFloatToInts(u, b);
        }
    }

    [Fact]
    public void All16BitShortAndUShortInputsConvertCorrectly()
    {
        ExactRounding.Mode[] modes = [ExactRounding.Mode.NearestEven, ExactRounding.Mode.TowardZero, ExactRounding.Mode.Down, ExactRounding.Mode.Up];
        for (uint raw = 0; raw < AllHalfBitsCount; raw++)
        {
            var s = unchecked((short)raw);
            var u = (ushort)raw;
            Assert.Equal(modes.Select(m => RefIntTo16(s, m, isHalf: true)), new[] { __short2half_rn(s), __short2half_rz(s), __short2half_rd(s), __short2half_ru(s) }.Select(__half_as_ushort));
            Assert.Equal(modes.Select(m => RefIntTo16(u, m, isHalf: true)), new[] { __ushort2half_rn(u), __ushort2half_rz(u), __ushort2half_rd(u), __ushort2half_ru(u) }.Select(__half_as_ushort));
            Assert.Equal(modes.Select(m => RefIntTo16(s, m, isHalf: false)), new[] { __short2bfloat16_rn(s), __short2bfloat16_rz(s), __short2bfloat16_rd(s), __short2bfloat16_ru(s) }.Select(__bfloat16_as_ushort));
            Assert.Equal(modes.Select(m => RefIntTo16(u, m, isHalf: false)), new[] { __ushort2bfloat16_rn(u), __ushort2bfloat16_rz(u), __ushort2bfloat16_rd(u), __ushort2bfloat16_ru(u) }.Select(__bfloat16_as_ushort));
        }
    }

    [Fact]
    public void ReflectionFindsEveryDocumentedConversionPackingAndReinterpretMethod()
    {
        var methods = typeof(CudaCalls).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
            .Select(m => (
                Attr: m.GetCustomAttribute<CudaNameAttribute>()?.Name,
                Return: m.ReturnType,
                Params: m.GetParameters().Select(p => p.ParameterType).ToArray()))
            .ToList();

        foreach (var (name, ret, parms) in ExpectedSignatures())
        {
            Assert.Contains(methods, m =>
                string.Equals(m.Attr, name, StringComparison.Ordinal)
                && m.Return == ret
                && m.Params.SequenceEqual(parms));
        }
    }

    private static void AssertBFloat16Packing()
    {
        var bNan = __ushort_as_bfloat16(0x7F81);
        var bNeg0 = __ushort_as_bfloat16(0x8000);
        var bOne = __ushort_as_bfloat16(0x3F80);
        var bTwo = __ushort_as_bfloat16(0x4000);

        Assert.Equal((ushort)0x7F81, __bfloat16_as_ushort(__short_as_bfloat16(unchecked((short)0x7F81))));
        Assert.Equal(unchecked((short)0x8000), __bfloat16_as_short(bNeg0));
        Assert.Equal((ushort)0x3F80, __bfloat16_as_ushort(__low2bfloat16(make_bfloat162(bOne, bTwo))));
        Assert.Equal((ushort)0x4000, __bfloat16_as_ushort(__high2bfloat16(make_bfloat162(bOne, bTwo))));

        var bp1 = __halves2bfloat162(bNan, bNeg0);
        var bp2 = make_bfloat162(bOne, bTwo);
        AssertPairBits((0x7F81, 0x7F81), __bfloat162bfloat162(bNan));
        AssertPairBits((0x7F81, 0x7F81), __low2bfloat162(bp1));
        AssertPairBits((0x8000, 0x8000), __high2bfloat162(bp1));
        AssertPairBits((0x7F81, 0x3F80), __lows2bfloat162(bp1, bp2));
        AssertPairBits((0x8000, 0x4000), __highs2bfloat162(bp1, bp2));
        AssertPairBits((0x8000, 0x7F81), __lowhigh2highlow(bp1));
        AssertPairBits((0x3F80, 0x3F80), __float2bfloat162_rn(1.0f));
        AssertPairBits((0x3F80, 0x4000), __floats2bfloat162_rn(1.0f, 2.0f));
        AssertPairBits((0x3F80, 0x4000), __float22bfloat162_rn(new float2 { x = 1.0f, y = 2.0f }));
        Assert.Equal(0x80000000u, BitConverter.SingleToUInt32Bits(__high2float(bp1)));
        Assert.Equal(0x3F800000u, BitConverter.SingleToUInt32Bits(__low2float(bp2)));
        Assert.Equal(0x40000000u, BitConverter.SingleToUInt32Bits(__bfloat1622float2(bp2).y));
    }

    private static void AssertPairBits((ushort X, ushort Y) expected, Half2 actual) =>
        Assert.Equal(expected, (__half_as_ushort(actual.x), __half_as_ushort(actual.y)));

    private static void AssertPairBits((ushort X, ushort Y) expected, BFloat16x2 actual) =>
        Assert.Equal(expected, (__bfloat16_as_ushort(actual.x), __bfloat16_as_ushort(actual.y)));

    private static void VerifySmallFloatToInts(ushort bits, Half h)
    {
        var f = __half2float(h);
        Assert.Equal(BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf(bits)), BitConverter.SingleToUInt32Bits(f));
        Assert.Equal((sbyte)RefFloatToInt(f, ExactRounding.Mode.TowardZero, sbyte.MinValue, sbyte.MaxValue, 0), __half2char_rz(h));
        Assert.Equal((byte)RefFloatToUInt(f, ExactRounding.Mode.TowardZero, byte.MaxValue, 0), __half2uchar_rz(h));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.NearestEven, short.MinValue, short.MaxValue, 0), __half2short_rn(h));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.TowardZero, short.MinValue, short.MaxValue, 0), __half2short_rz(h));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.Down, short.MinValue, short.MaxValue, 0), __half2short_rd(h));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.Up, short.MinValue, short.MaxValue, 0), __half2short_ru(h));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.NearestEven, ushort.MaxValue, 0), __half2ushort_rn(h));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.TowardZero, ushort.MaxValue, 0), __half2ushort_rz(h));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.Down, ushort.MaxValue, 0), __half2ushort_rd(h));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.Up, ushort.MaxValue, 0), __half2ushort_ru(h));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.NearestEven, int.MinValue, int.MaxValue, 0), __half2int_rn(h));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.TowardZero, int.MinValue, int.MaxValue, 0), __half2int_rz(h));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.Down, int.MinValue, int.MaxValue, 0), __half2int_rd(h));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.Up, int.MinValue, int.MaxValue, 0), __half2int_ru(h));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.NearestEven, uint.MaxValue, 0), __half2uint_rn(h));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.TowardZero, uint.MaxValue, 0), __half2uint_rz(h));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.Down, uint.MaxValue, 0), __half2uint_rd(h));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.Up, uint.MaxValue, 0), __half2uint_ru(h));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.NearestEven, long.MinValue, long.MaxValue, long.MinValue), __half2ll_rn(h));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.TowardZero, long.MinValue, long.MaxValue, long.MinValue), __half2ll_rz(h));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.Down, long.MinValue, long.MaxValue, long.MinValue), __half2ll_rd(h));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.Up, long.MinValue, long.MaxValue, long.MinValue), __half2ll_ru(h));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.NearestEven, ulong.MaxValue, 1UL << 63), __half2ull_rn(h));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.TowardZero, ulong.MaxValue, 1UL << 63), __half2ull_rz(h));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.Down, ulong.MaxValue, 1UL << 63), __half2ull_rd(h));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.Up, ulong.MaxValue, 1UL << 63), __half2ull_ru(h));
    }

    private static void VerifySmallFloatToInts(ushort bits, BFloat16 b)
    {
        var f = __bfloat162float(b);
        Assert.Equal((uint)bits << 16, BitConverter.SingleToUInt32Bits(f));
        Assert.Equal((sbyte)RefFloatToInt(f, ExactRounding.Mode.TowardZero, sbyte.MinValue, sbyte.MaxValue, 0), __bfloat162char_rz(b));
        Assert.Equal((byte)RefFloatToUInt(f, ExactRounding.Mode.TowardZero, byte.MaxValue, 0), __bfloat162uchar_rz(b));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.NearestEven, short.MinValue, short.MaxValue, 0), __bfloat162short_rn(b));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.TowardZero, short.MinValue, short.MaxValue, 0), __bfloat162short_rz(b));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.Down, short.MinValue, short.MaxValue, 0), __bfloat162short_rd(b));
        Assert.Equal((short)RefFloatToInt(f, ExactRounding.Mode.Up, short.MinValue, short.MaxValue, 0), __bfloat162short_ru(b));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.NearestEven, ushort.MaxValue, 0), __bfloat162ushort_rn(b));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.TowardZero, ushort.MaxValue, 0), __bfloat162ushort_rz(b));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.Down, ushort.MaxValue, 0), __bfloat162ushort_rd(b));
        Assert.Equal((ushort)RefFloatToUInt(f, ExactRounding.Mode.Up, ushort.MaxValue, 0), __bfloat162ushort_ru(b));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.NearestEven, int.MinValue, int.MaxValue, 0), __bfloat162int_rn(b));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.TowardZero, int.MinValue, int.MaxValue, 0), __bfloat162int_rz(b));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.Down, int.MinValue, int.MaxValue, 0), __bfloat162int_rd(b));
        Assert.Equal((int)RefFloatToInt(f, ExactRounding.Mode.Up, int.MinValue, int.MaxValue, 0), __bfloat162int_ru(b));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.NearestEven, uint.MaxValue, 0), __bfloat162uint_rn(b));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.TowardZero, uint.MaxValue, 0), __bfloat162uint_rz(b));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.Down, uint.MaxValue, 0), __bfloat162uint_rd(b));
        Assert.Equal((uint)RefFloatToUInt(f, ExactRounding.Mode.Up, uint.MaxValue, 0), __bfloat162uint_ru(b));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.NearestEven, long.MinValue, long.MaxValue, long.MinValue), __bfloat162ll_rn(b));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.TowardZero, long.MinValue, long.MaxValue, long.MinValue), __bfloat162ll_rz(b));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.Down, long.MinValue, long.MaxValue, long.MinValue), __bfloat162ll_rd(b));
        Assert.Equal(RefFloatToInt(f, ExactRounding.Mode.Up, long.MinValue, long.MaxValue, long.MinValue), __bfloat162ll_ru(b));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.NearestEven, ulong.MaxValue, 1UL << 63), __bfloat162ull_rn(b));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.TowardZero, ulong.MaxValue, 1UL << 63), __bfloat162ull_rz(b));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.Down, ulong.MaxValue, 1UL << 63), __bfloat162ull_rd(b));
        Assert.Equal(RefFloatToUInt(f, ExactRounding.Mode.Up, ulong.MaxValue, 1UL << 63), __bfloat162ull_ru(b));
    }

    private static BigInteger RefRoundToBigInt(float value, ExactRounding.Mode mode)
    {
        var bits = BitConverter.DoubleToUInt64Bits(value);
        var negative = (bits >> 63) != 0;
        var expField = (int)((bits >> 52) & 0x7FF);
        var sig = bits & ((1UL << 52) - 1);
        var exp = expField == 0 ? -1074 : expField - 1075;
        if (expField != 0)
        {
            sig |= 1UL << 52;
        }

        if (exp >= 0)
        {
            var mag = new BigInteger(sig) << exp;
            return negative ? -mag : mag;
        }

        var shift = -exp;
        var num = new BigInteger(sig);
        var den = BigInteger.One << shift;
        var q = BigInteger.DivRem(num, den, out var rem);
        var away = mode switch
        {
            ExactRounding.Mode.NearestEven => (rem << 1) > den || ((rem << 1) == den && !q.IsEven),
            ExactRounding.Mode.Up => !negative && !rem.IsZero,
            ExactRounding.Mode.Down => negative && !rem.IsZero,
            _ => false,
        };
        if (away)
        {
            q++;
        }

        return negative ? -q : q;
    }

    private static long RefFloatToInt(float value, ExactRounding.Mode mode, long min, long max, long nanValue)
    {
        if (float.IsNaN(value))
        {
            return nanValue;
        }

        if (float.IsInfinity(value))
        {
            return value > 0 ? max : min;
        }

        var n = RefRoundToBigInt(value, mode);
        return n <= min ? min : n >= max ? max : (long)n;
    }

    private static ulong RefFloatToUInt(float value, ExactRounding.Mode mode, ulong max, ulong nanValue)
    {
        if (float.IsNaN(value))
        {
            return nanValue;
        }

        if (float.IsInfinity(value))
        {
            return value > 0 ? max : 0;
        }

        var n = RefRoundToBigInt(value, mode);
        return n <= 0 ? 0 : n >= max ? max : (ulong)n;
    }

    private static ushort RefIntTo16(int value, ExactRounding.Mode mode, bool isHalf)
    {
        if (value == 0)
        {
            return 0;
        }

        var negative = value < 0;
        var mag = new BigInteger(Math.Abs(value));
        var precision = isHalf ? 11 : 8;
        var fracBits = isHalf ? 10 : 7;
        var bias = isHalf ? 15 : 127;
        var maxExp = isHalf ? 15 : 127;
        var inf = (ushort)(isHalf ? 0x7C00 : 0x7F80);
        var sign = negative ? (ushort)0x8000 : (ushort)0;

        var bitLen = (int)mag.GetBitLength();
        var exp = bitLen - 1;
        var shift = bitLen - precision;
        BigInteger q;
        bool away = false;
        if (shift <= 0)
        {
            q = mag << -shift;
        }
        else
        {
            var den = BigInteger.One << shift;
            q = BigInteger.DivRem(mag, den, out var rem);
            away = mode switch
            {
                ExactRounding.Mode.NearestEven => (rem << 1) > den || ((rem << 1) == den && !q.IsEven),
                ExactRounding.Mode.Up => !negative && !rem.IsZero,
                ExactRounding.Mode.Down => negative && !rem.IsZero,
                _ => false,
            };
        }

        if (away)
        {
            q++;
        }

        if (q == BigInteger.One << precision)
        {
            q >>= 1;
            exp++;
        }

        if (exp > maxExp)
        {
            var toInf = mode == ExactRounding.Mode.NearestEven
                || (mode == ExactRounding.Mode.Up && !negative)
                || (mode == ExactRounding.Mode.Down && negative);
            return (ushort)(sign | (toInf ? inf : (ushort)(inf - 1)));
        }

        return (ushort)(sign | ((exp + bias) << fracBits) | ((int)q - (1 << fracBits)));
    }

    private static (string Name, Type Return, Type[] Params)[] ExpectedSignatures()
    {
        var list = new List<(string, Type, Type[])>();
        AddFamily(list, "half", "half2", "halves", typeof(Half), typeof(Half2));
        AddFamily(list, "bfloat16", "bfloat162", "halves", typeof(BFloat16), typeof(BFloat16x2));
        return [.. list];
    }

    private static void AddFamily(List<(string, Type, Type[])> list, string s, string p, string plural, Type scalar, Type pair)
    {
        string[] modes = ["rn", "rz", "rd", "ru"];
        list.Add(($"__{p}2float2", typeof(float2), [pair]));
        list.Add(($"__{s}2{p}", pair, [scalar]));
        list.Add(($"__{s}2char_rz", typeof(sbyte), [scalar]));
        list.Add(($"__{s}2uchar_rz", typeof(byte), [scalar]));
        list.Add(($"__{s}2float", typeof(float), [scalar]));
        list.Add(($"__{s}_as_short", typeof(short), [scalar]));
        list.Add(($"__{s}_as_ushort", typeof(ushort), [scalar]));
        list.Add(($"__short_as_{s}", scalar, [typeof(short)]));
        list.Add(($"__ushort_as_{s}", scalar, [typeof(ushort)]));
        list.Add(($"__double2{s}", scalar, [typeof(double)]));
        list.Add(($"__float2{s}", scalar, [typeof(float)]));
        list.Add(($"__float2{p}_rn", pair, [typeof(float)]));
        list.Add(($"__float22{p}_rn", pair, [typeof(float2)]));
        list.Add(($"__floats2{p}_rn", pair, [typeof(float), typeof(float)]));
        list.Add(($"__{plural}2{p}", pair, [scalar, scalar]));
        list.Add(($"make_{p}", pair, [scalar, scalar]));
        list.Add(($"__low2{s}", scalar, [pair]));
        list.Add(($"__high2{s}", scalar, [pair]));
        list.Add(($"__low2{p}", pair, [pair]));
        list.Add(($"__high2{p}", pair, [pair]));
        list.Add(($"__lows2{p}", pair, [pair, pair]));
        list.Add(($"__highs2{p}", pair, [pair, pair]));
        list.Add(($"__lowhigh2highlow", pair, [pair]));
        list.Add(($"__low2float", typeof(float), [pair]));
        list.Add(($"__high2float", typeof(float), [pair]));
        foreach (var mode in modes)
        {
            list.Add(($"__float2{s}_{mode}", scalar, [typeof(float)]));
            list.Add(($"__{s}2short_{mode}", typeof(short), [scalar]));
            list.Add(($"__{s}2ushort_{mode}", typeof(ushort), [scalar]));
            list.Add(($"__{s}2int_{mode}", typeof(int), [scalar]));
            list.Add(($"__{s}2uint_{mode}", typeof(uint), [scalar]));
            list.Add(($"__{s}2ll_{mode}", typeof(long), [scalar]));
            list.Add(($"__{s}2ull_{mode}", typeof(ulong), [scalar]));
            list.Add(($"__short2{s}_{mode}", scalar, [typeof(short)]));
            list.Add(($"__ushort2{s}_{mode}", scalar, [typeof(ushort)]));
            list.Add(($"__int2{s}_{mode}", scalar, [typeof(int)]));
            list.Add(($"__uint2{s}_{mode}", scalar, [typeof(uint)]));
            list.Add(($"__ll2{s}_{mode}", scalar, [typeof(long)]));
            list.Add(($"__ull2{s}_{mode}", scalar, [typeof(ulong)]));
        }
    }
}
