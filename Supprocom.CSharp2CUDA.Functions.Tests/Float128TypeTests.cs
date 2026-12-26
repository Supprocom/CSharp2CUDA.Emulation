using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Float128TypeTests
{
    private const string OneHex = "3fff0000000000000000000000000000";
    private const string NegZeroHex = "80000000000000000000000000000000";
    private const string PosZeroHex = "00000000000000000000000000000000";
    private const string QuietNanHex = "7fff8000000000000000000000000000";
    private const string OtherNanHex = "7fff0000000000000000000000000001";

    [Fact]
    public void T01FromDoubleZeroPointOne()
    {
        __float128 value = 0.1;
        AssertBits("3ffb999999999999a000000000000000", value);
    }

    [Fact]
    public void T02FromInt64MaxValue()
    {
        __float128 value = long.MaxValue;
        AssertBits("403dfffffffffffffffc000000000000", value);
    }

    [Fact]
    public void T03FromUInt64MaxValue()
    {
        __float128 value = ulong.MaxValue;
        AssertBits("403efffffffffffffffe000000000000", value);
    }

    [Fact]
    public void T04FromUInt128TieToEvenDown()
    {
        var value = (__float128)((UInt128.One << 113) + 1);
        AssertBits("40700000000000000000000000000000", value);
    }

    [Fact]
    public void T05FromUInt128TieToEvenUp()
    {
        var value = (__float128)((UInt128.One << 113) + 3);
        AssertBits("40700000000000000000000000000002", value);
    }

    [Fact]
    public void T06FromDoubleEpsilon()
    {
        __float128 value = double.Epsilon;
        AssertBits("3bcd0000000000000000000000000000", value);
    }

    [Fact]
    public void T07ToDoubleSingleRounding()
    {
        var value = FromHex("3fff0000000000000800000000001000");
        Assert.Equal(0x3ff0000000000001UL, BitConverter.DoubleToUInt64Bits((double)value));
    }

    [Fact]
    public void T08ToSingleSingleRounding()
    {
        var value = FromHex("3fff0000010000000010000000000000");
        Assert.Equal(0x3f800001U, BitConverter.SingleToUInt32Bits((float)value));
    }

    [Fact]
    public void T09ToHalfSingleRounding()
    {
        var value = FromHex("3fff0020000000000000000100000000");
        Assert.Equal((ushort)0x3c01, BitConverter.HalfToUInt16Bits((Half)value));
    }

    [Fact]
    public void T10ToDoubleOverflowBecomesInfinity()
    {
        var value = FromHex("7ffeffffffffffffffffffffffffffff");
        Assert.Equal(0x7ff0000000000000UL, BitConverter.DoubleToUInt64Bits((double)value));
    }

    [Fact]
    public void T11ToInt64TruncatesTowardZero()
    {
        var value = FromHex("c0004000000000000000000000000000");
        Assert.Equal(-2L, (long)value);
    }

    [Fact]
    public void T12SignedZerosCompareEqual()
    {
        var negZero = FromHex(NegZeroHex);
        var posZero = FromHex(PosZeroHex);
        Assert.True(negZero == posZero);
        Assert.False(negZero < posZero);
        Assert.False(negZero != posZero);
    }

    [Fact]
    public void T13NanComparisonsAreUnordered()
    {
        var nan = FromHex(QuietNanHex);
        var nanOther = nan;
        var one = FromHex(OneHex);
        Assert.True(nan != nanOther);
        Assert.False(nan == nanOther);
        Assert.False(nan <= one);
        Assert.False(nan > one);
        Assert.False(nan < one);
        Assert.False(nan >= one);
    }

    [Fact]
    public void T14NegativeOrdering()
    {
        __float128 negOne = -1;
        __float128 negTwo = -2;
        Assert.False(negOne < negTwo);
        Assert.True(negTwo < negOne);
    }

    [Fact]
    public void T15RepeatedAdditionKeepsQuadPrecision()
    {
        var x = FromHex("3ffd5555555555555555555555555555");
        AssertBits(OneHex, x + x + x);
    }

    [Fact]
    public void T16SizeAndAlignmentAreSixteenBytes()
    {
        var sample = new PaddedQuad(1, FromHex(OneHex));
        Assert.Equal((byte)1, sample.Tag);
        AssertBits(OneHex, sample.Value);
        Assert.Equal(16, Unsafe.SizeOf<__float128>());
        Assert.Equal(32, Unsafe.SizeOf<PaddedQuad>());
        Assert.Equal(16, (int)Marshal.OffsetOf<PaddedQuad>(nameof(PaddedQuad.Value)));
    }

    [Fact]
    public void T17ToBFloat16SingleRounding()
    {
        var value = FromHex("3fff0100000001000000000000000000");
        var raw = (__nv_bfloat16_raw)(BFloat16)value;
        Assert.Equal((ushort)0x3f81, raw.x);
    }

    [Fact]
    public void T18ToDoubleSubnormalSingleRounding()
    {
        var value = FromHex("3bcc0000000000000000800000000000");
        Assert.Equal(0x0000000000000001UL, BitConverter.DoubleToUInt64Bits((double)value));
    }

    [Fact]
    public void T19FromNegativeInt128TieToEven()
    {
        var value = (__float128)(-((Int128.One << 113) + 3));
        AssertBits("c0700000000000000000000000000002", value);
    }

    [Fact]
    public void T20NanOutOfRangeAndBoolConversions()
    {
        var nan = FromHex(QuietNanHex);
        __float128 thousand = 1000;
        var negTwoPointFive = FromHex("c0004000000000000000000000000000");
        Assert.Equal(0, (int)nan);
        Assert.Equal((sbyte)127, (sbyte)thousand);
        Assert.Equal(0U, (uint)negTwoPointFive);
        Assert.True((bool)nan);
        Assert.False((bool)FromHex(NegZeroHex));
        Assert.False((bool)FromHex(PosZeroHex));
    }

    [Fact]
    public void T21EqualsAndHashCodeFollowDotNetConvention()
    {
        var nanA = FromHex(QuietNanHex);
        var nanB = FromHex(OtherNanHex);
        var negZero = FromHex(NegZeroHex);
        var posZero = FromHex(PosZeroHex);
        Assert.True(nanA.Equals(nanB));
        Assert.True(nanA.Equals((object)nanB));
        Assert.Equal(nanA.GetHashCode(), nanB.GetHashCode());
        Assert.True(negZero.Equals(posZero));
        Assert.Equal(negZero.GetHashCode(), posZero.GetHashCode());
    }

    [Fact]
    public void T22ToStringFormatsAsPrefixedLowercaseHex()
    {
        var one = FromHex(OneHex);
        Assert.Equal("0x3fff0000000000000000000000000000", one.ToString());
    }

    [Fact]
    public void T23MulSubDivOperators()
    {
        __float128 five = 5;
        __float128 half = 0.5;
        __float128 twoPointFive = 2.5;
        __float128 two = 2;
        const string expected = "40004000000000000000000000000000";
        AssertBits(expected, five * half);
        AssertBits(expected, five - twoPointFive);
        AssertBits(expected, five / two);
    }

    [Fact]
    public void T24IncrementAndDecrementOperators()
    {
        var value = FromHex("3fff8000000000000000000000000000");
        var incremented = ++value;
        AssertBits("40004000000000000000000000000000", incremented);
        var decremented = --value;
        AssertBits("3fff8000000000000000000000000000", decremented);
    }

    [Fact]
    public void UnaryPlusAndMinusFlipOnlySignBit()
    {
        var nan = FromHex(OtherNanHex);
        AssertBits(OtherNanHex, +nan);
        AssertBits("ffff0000000000000000000000000001", -nan);
        AssertBits(NegZeroHex, -FromHex(PosZeroHex));
        AssertBits(PosZeroHex, -FromHex(NegZeroHex));
    }

    [Fact]
    public void RemainingImplicitAndExplicitConversionsRoundTrip()
    {
        __float128 fromSByte = (sbyte)-5;
        __float128 fromByte = (byte)5;
        __float128 fromShort = (short)-5;
        __float128 fromUShort = (ushort)5;
        __float128 fromInt = -5;
        __float128 fromUInt = 5U;
        __float128 fromCLong = new CLong(-5);
        __float128 fromCULong = new CULong(5);
        __float128 fromHalf = (Half)1.5f;
        __float128 fromBf16 = (BFloat16)1.5f;
        __float128 fromSingle = 1.5f;
        Assert.Equal((sbyte)-5, (sbyte)fromSByte);
        Assert.Equal((byte)5, (byte)fromByte);
        Assert.Equal((short)-5, (short)fromShort);
        Assert.Equal((ushort)5, (ushort)fromUShort);
        Assert.Equal(-5, (int)fromInt);
        Assert.Equal(5U, (uint)fromUInt);
        Assert.Equal((nint)(-5), ((CLong)fromCLong).Value);
        Assert.Equal((nuint)5, ((CULong)fromCULong).Value);
        Assert.Equal((ulong)5, (ulong)fromUInt);
        Assert.Equal((Int128)(-5), (Int128)fromCLong);
        Assert.Equal((UInt128)5, (UInt128)fromCULong);
        Assert.Equal(fromHalf.ToBits(), fromBf16.ToBits());
        Assert.Equal(fromHalf.ToBits(), fromSingle.ToBits());
    }

    [Fact]
    public void Atomic128ExchAndCasAcceptFloat128()
    {
        var first = FromHex(OneHex);
        var second = FromHex("40000000000000000000000000000000");
        var third = FromHex("40008000000000000000000000000000");
        var target = first;
        Assert.Equal(first.ToBits(), atomicExch(ref target, second).ToBits());
        Assert.Equal(second.ToBits(), target.ToBits());
        Assert.Equal(second.ToBits(), atomicExch_block(ref target, first).ToBits());
        Assert.Equal(first.ToBits(), target.ToBits());
        Assert.Equal(first.ToBits(), atomicCAS(ref target, second, third).ToBits());
        Assert.Equal(first.ToBits(), target.ToBits());
        Assert.Equal(first.ToBits(), atomicCAS_block(ref target, first, third).ToBits());
        Assert.Equal(third.ToBits(), target.ToBits());
    }

    private static __float128 FromHex(string hex) =>
        __float128.FromBits(UInt128.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture));

    private static void AssertBits(string expectedHex, __float128 actual)
    {
        var expected = UInt128.Parse(expectedHex, NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        Assert.Equal(expected.ToString("x32", CultureInfo.InvariantCulture), actual.ToBits().ToString("x32", CultureInfo.InvariantCulture));
    }

    [StructLayout(LayoutKind.Sequential)]
    private readonly struct PaddedQuad
    {
        public readonly byte Tag;
        public readonly __float128 Value;

        public PaddedQuad(byte tag, __float128 value)
        {
            Tag = tag;
            Value = value;
        }
    }
}
