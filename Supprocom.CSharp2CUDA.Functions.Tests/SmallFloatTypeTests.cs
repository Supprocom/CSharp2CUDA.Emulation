using System.Runtime.CompilerServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatTypeTests
{
    [Fact]
    public void BFloat16NegativeZeroEqualsPositiveZero()
    {
        var negZero = new BFloat16(0x8000);
        var posZero = new BFloat16(0x0000);
        Assert.True(negZero == posZero);
        Assert.False(negZero != posZero);
        Assert.True(negZero.Equals(posZero));
        Assert.Equal(posZero.GetHashCode(), negZero.GetHashCode());
    }

    [Fact]
    public void BFloat16NanComparisonAndEqualsFollowHalf()
    {
        var nanA = new BFloat16(0x7FC0);
        var nanACopy = new BFloat16(0x7FC0);
        var nanB = new BFloat16(0x7F81);
        Assert.False(nanA == nanACopy);
        Assert.True(nanA != nanACopy);
        Assert.True(nanA.Equals(nanACopy));
        Assert.True(nanA.Equals(nanB));
        Assert.Equal(nanA.GetHashCode(), nanB.GetHashCode());
    }

    [Fact]
    public void Half2ComparisonsRequireBothComponentsAndUseUnorderedNotEqual()
    {
        var oneOne = new Half2(BitConverter.UInt16BitsToHalf(0x3C00), BitConverter.UInt16BitsToHalf(0x3C00));
        var oneTwo = new Half2(BitConverter.UInt16BitsToHalf(0x3C00), BitConverter.UInt16BitsToHalf(0x4000));
        var twoTwo = new Half2(BitConverter.UInt16BitsToHalf(0x4000), BitConverter.UInt16BitsToHalf(0x4000));
        var nanOne = new Half2(BitConverter.UInt16BitsToHalf(0x7E00), BitConverter.UInt16BitsToHalf(0x3C00));
        var nanOneCopy = new Half2(BitConverter.UInt16BitsToHalf(0x7E00), BitConverter.UInt16BitsToHalf(0x3C00));

        Assert.False(oneOne != oneTwo);
        Assert.True(oneOne != twoTwo);
        Assert.False(oneOne == oneTwo);
        Assert.True(nanOne != oneTwo);
        Assert.False(nanOne == nanOneCopy);
        Assert.True(nanOne.Equals(nanOneCopy));
        Assert.False(oneOne < oneTwo);
        Assert.True(oneOne <= oneTwo);
        Assert.True(oneOne < twoTwo);
        Assert.True(twoTwo > oneOne);
        Assert.True(twoTwo >= oneTwo);
        Assert.False(oneTwo > oneOne);
        Assert.False(nanOne < twoTwo);
        Assert.False(nanOne <= twoTwo);
        Assert.False(nanOne > oneOne);
        Assert.False(nanOne >= oneOne);
    }

    [Fact]
    public void BFloat16x2ComparisonsRequireBothComponentsAndUseUnorderedNotEqual()
    {
        var oneOne = new BFloat16x2(new BFloat16(0x3F80), new BFloat16(0x3F80));
        var oneTwo = new BFloat16x2(new BFloat16(0x3F80), new BFloat16(0x4000));
        var twoTwo = new BFloat16x2(new BFloat16(0x4000), new BFloat16(0x4000));
        var nanOne = new BFloat16x2(new BFloat16(0x7FC0), new BFloat16(0x3F80));
        var nanOneCopy = new BFloat16x2(new BFloat16(0x7FC0), new BFloat16(0x3F80));

        Assert.False(oneOne != oneTwo);
        Assert.True(oneOne != twoTwo);
        Assert.False(oneOne == oneTwo);
        Assert.True(nanOne != oneTwo);
        Assert.False(nanOne == nanOneCopy);
        Assert.True(nanOne.Equals(nanOneCopy));
        Assert.Equal(
            new BFloat16x2(new BFloat16(0x8000), new BFloat16(0x3F80)).GetHashCode(),
            new BFloat16x2(new BFloat16(0x0000), new BFloat16(0x3F80)).GetHashCode());
        Assert.True(oneOne <= oneTwo);
        Assert.True(oneOne < twoTwo);
        Assert.True(twoTwo > oneOne);
        Assert.True(twoTwo >= oneTwo);
        Assert.False(oneOne < oneTwo);
        Assert.False(oneTwo > oneOne);
    }

    [Theory]
    [InlineData((ushort)0x3F80, (ushort)0x3B80, (ushort)0x3F80)]
    [InlineData((ushort)0x3F81, (ushort)0x3B80, (ushort)0x3F82)]
    [InlineData((ushort)0x7F7F, (ushort)0x7F7F, (ushort)0x7F80)]
    public void BFloat16AdditionMatchesExpectedBits(ushort aBits, ushort bBits, ushort expectedBits)
    {
        var result = new BFloat16(aBits) + new BFloat16(bBits);
        Assert.Equal(expectedBits, result.Bits);
    }

    [Theory]
    [InlineData((ushort)0x0080, (ushort)0x3F00, (ushort)0x0040)]
    [InlineData((ushort)0x0001, (ushort)0x3F00, (ushort)0x0000)]
    public void BFloat16MultiplicationMatchesExpectedBits(ushort aBits, ushort bBits, ushort expectedBits)
    {
        var result = new BFloat16(aBits) * new BFloat16(bBits);
        Assert.Equal(expectedBits, result.Bits);
    }

    [Fact]
    public void BFloat16UnaryOperatorsAndRemainingArithmeticMatchExpectedBits()
    {
        Assert.Equal((ushort)0x8000, (-new BFloat16(0x0000)).Bits);
        Assert.Equal((ushort)0x0000, (-new BFloat16(0x8000)).Bits);
        Assert.Equal((ushort)0xFFC1, (-new BFloat16(0x7FC1)).Bits);
        Assert.Equal((ushort)0x8000, (+new BFloat16(0x8000)).Bits);
        Assert.Equal((ushort)0x3EAB, (new BFloat16(0x3F80) / new BFloat16(0x4040)).Bits);
        Assert.Equal((ushort)0x3F80, (new BFloat16(0x4000) - new BFloat16(0x3F80)).Bits);

        var value = new BFloat16(0x3F80);
        value++;
        Assert.Equal((ushort)0x4000, value.Bits);
        value--;
        Assert.Equal((ushort)0x3F80, value.Bits);
        value += new BFloat16(0x3B80);
        Assert.Equal((ushort)0x3F80, value.Bits);
        value -= new BFloat16(0x3F00);
        Assert.Equal((ushort)0x3F00, value.Bits);
        value *= new BFloat16(0x4040);
        Assert.Equal((ushort)0x3FC0, value.Bits);
        value /= new BFloat16(0x3FC0);
        Assert.Equal((ushort)0x3F80, value.Bits);

        Assert.True(new BFloat16(0x3F80) < new BFloat16(0x4000));
        Assert.True(new BFloat16(0x3F80) <= new BFloat16(0x3F80));
        Assert.True(new BFloat16(0x4000) > new BFloat16(0x3F80));
        Assert.True(new BFloat16(0x3F80) >= new BFloat16(0x3F80));
        Assert.False(new BFloat16(0x7FC0) < new BFloat16(0x4000));
        Assert.False(new BFloat16(0x7FC0) <= new BFloat16(0x4000));
        Assert.False(new BFloat16(0x7FC0) > new BFloat16(0x4000));
        Assert.False(new BFloat16(0x7FC0) >= new BFloat16(0x4000));
    }

    [Fact]
    public void PairArithmeticAndUnaryOperatorsActPerComponent()
    {
        var h = new Half2(BitConverter.UInt16BitsToHalf(0x0000), BitConverter.UInt16BitsToHalf(0x7D01));
        var negH = -h;
        Assert.Equal((ushort)0x8000, BitConverter.HalfToUInt16Bits(negH.x));
        Assert.Equal((ushort)0xFD01, BitConverter.HalfToUInt16Bits(negH.y));
        Assert.Equal((ushort)0x0000, BitConverter.HalfToUInt16Bits((+h).x));

        var ha = new Half2((Half)1.0f, (Half)2.0f);
        var hb = new Half2((Half)3.0f, (Half)4.0f);
        Assert.Equal(new Half2((Half)4.0f, (Half)6.0f), ha + hb);
        Assert.Equal(new Half2((Half)(-2.0f), (Half)(-2.0f)), ha - hb);
        Assert.Equal(new Half2((Half)3.0f, (Half)8.0f), ha * hb);
        Assert.Equal(new Half2((Half)3.0f, (Half)2.0f), hb / ha);
        ha++;
        Assert.Equal(new Half2((Half)2.0f, (Half)3.0f), ha);
        ha--;
        Assert.Equal(new Half2((Half)1.0f, (Half)2.0f), ha);
        ha += hb;
        Assert.Equal(new Half2((Half)4.0f, (Half)6.0f), ha);

        var ba = new BFloat16x2(new BFloat16(0x3F80), new BFloat16(0x0000));
        var negB = -ba;
        Assert.Equal((ushort)0xBF80, negB.x.Bits);
        Assert.Equal((ushort)0x8000, negB.y.Bits);
        Assert.Equal((ushort)0x0000, (+ba).y.Bits);

        var bb = new BFloat16x2(new BFloat16(0x4000), new BFloat16(0x4080));
        Assert.Equal(new BFloat16x2(new BFloat16(0x4040), new BFloat16(0x4080)), ba + bb);
        Assert.Equal(new BFloat16x2(new BFloat16(0xBF80), new BFloat16(0xC080)), ba - bb);
        Assert.Equal(new BFloat16x2(new BFloat16(0x4000), new BFloat16(0x0000)), ba * bb);
        Assert.Equal(new BFloat16x2(new BFloat16(0x3F00), new BFloat16(0x0000)), ba / bb);
        ba++;
        Assert.Equal(new BFloat16x2(new BFloat16(0x4000), new BFloat16(0x3F80)), ba);
        ba--;
        Assert.Equal(new BFloat16x2(new BFloat16(0x3F80), new BFloat16(0x0000)), ba);
    }

    [Theory]
    [InlineData(nameof(CudaCalls.CUDART_INF_FP16), (ushort)0x7C00)]
    [InlineData(nameof(CudaCalls.CUDART_MAX_NORMAL_FP16), (ushort)0x7BFF)]
    [InlineData(nameof(CudaCalls.CUDART_MIN_DENORM_FP16), (ushort)0x0001)]
    [InlineData(nameof(CudaCalls.CUDART_NAN_FP16), (ushort)0x7FFF)]
    [InlineData(nameof(CudaCalls.CUDART_NEG_ZERO_FP16), (ushort)0x8000)]
    [InlineData(nameof(CudaCalls.CUDART_ONE_FP16), (ushort)0x3C00)]
    [InlineData(nameof(CudaCalls.CUDART_ZERO_FP16), (ushort)0x0000)]
    public void HalfConstantsHaveExactCudaBits(string name, ushort expectedBits)
    {
        var value = (Half)typeof(CudaCalls).GetProperty(name)!.GetValue(null)!;
        Assert.Equal(expectedBits, BitConverter.HalfToUInt16Bits(value));
    }

    [Theory]
    [InlineData(nameof(CudaCalls.CUDART_INF_BF16), (ushort)0x7F80)]
    [InlineData(nameof(CudaCalls.CUDART_MAX_NORMAL_BF16), (ushort)0x7F7F)]
    [InlineData(nameof(CudaCalls.CUDART_MIN_DENORM_BF16), (ushort)0x0001)]
    [InlineData(nameof(CudaCalls.CUDART_NAN_BF16), (ushort)0x7FFF)]
    [InlineData(nameof(CudaCalls.CUDART_NEG_ZERO_BF16), (ushort)0x8000)]
    [InlineData(nameof(CudaCalls.CUDART_ONE_BF16), (ushort)0x3F80)]
    [InlineData(nameof(CudaCalls.CUDART_ZERO_BF16), (ushort)0x0000)]
    public void BFloat16ConstantsHaveExactCudaBits(string name, ushort expectedBits)
    {
        var value = (BFloat16)typeof(CudaCalls).GetProperty(name)!.GetValue(null)!;
        Assert.Equal(expectedBits, value.Bits);
    }

    [Fact]
    public void RawAndPairTypesHaveExactSizes()
    {
        Assert.Equal(4, Unsafe.SizeOf<__half2_raw>());
        Assert.Equal(4, Unsafe.SizeOf<Half2>());
        Assert.Equal(2, Unsafe.SizeOf<__half_raw>());
        Assert.Equal(2, Unsafe.SizeOf<__nv_bfloat16_raw>());
        Assert.Equal(4, Unsafe.SizeOf<__nv_bfloat162_raw>());
        Assert.Equal(2, Unsafe.SizeOf<BFloat16>());
        Assert.Equal(4, Unsafe.SizeOf<BFloat16x2>());
    }
}
