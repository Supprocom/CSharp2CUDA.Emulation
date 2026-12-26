using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Tf32Tests
{
    [Fact]
    public void TypeHasCudaNameLayoutAndDocumentedSurface()
    {
        var type = typeof(Tf32);
        var attr = type.GetCustomAttribute<CudaNameAttribute>();
        Assert.NotNull(attr);
        Assert.Equal("__nv_tf32", attr.Name);

        var probe = default(AfterByte);
        var offset = (int)Unsafe.ByteOffset(ref Unsafe.As<AfterByte, byte>(ref probe), ref Unsafe.As<Tf32, byte>(ref probe.Value));
        Assert.Equal(4, Unsafe.SizeOf<Tf32>());
        Assert.Equal(4, offset);
        Assert.Equal(8, Unsafe.SizeOf<AfterByte>());

        const BindingFlags DeclaredPublic = BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        Assert.Empty(type.GetFields(DeclaredPublic));
        Assert.Empty(type.GetProperties(DeclaredPublic));
        Assert.Equal(13, type.GetConstructors(DeclaredPublic).Length);

        var nonPublicFields = type.GetFields(BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly);
        Assert.Collection(nonPublicFields, field => Assert.True(field.IsAssembly));

        var explicitOperators = type.GetMethods(DeclaredPublic)
            .Where(m => string.Equals(m.Name, "op_Explicit", StringComparison.Ordinal))
            .ToArray();
        Assert.Equal(15, explicitOperators.Length);

        var publicNonSynthesized = type.GetMethods(DeclaredPublic)
            .Where(m => !m.IsSpecialName
                && m.GetBaseDefinition().DeclaringType == type
                && !m.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false)
                && !(string.Equals(m.Name, nameof(Equals), StringComparison.Ordinal)
                    && m.GetParameters() is [var other]
                    && other.ParameterType == type));
        Assert.Empty(publicNonSynthesized);
    }

    [Theory]
    [InlineData(0x3F801000U, 0x3F800000U)] // Row 1: halfway tie to even
    [InlineData(0x3F803000U, 0x3F804000U)] // Row 2: halfway tie to even (odd upper)
    [InlineData(0x3F801001U, 0x3F802000U)] // Row 3: just above halfway
    [InlineData(0x3DCCCCCDU, 0x3DCCC000U)] // Row 4: 0.1f
    [InlineData(0x7F7FFFFFU, 0x7F800000U)] // Row 5: carry reaches +infinity
    [InlineData(0x80000001U, 0x80000000U)] // Row 6: smallest negative subnormal to -0
    [InlineData(0x00001000U, 0x00000000U)] // Row 7: subnormal tie to even
    [InlineData(0x00003000U, 0x00004000U)] // Row 8: subnormal tie to even (odd upper)
    [InlineData(0x7F800000U, 0x7F800000U)] // Row 9: +infinity unchanged
    [InlineData(0xFF800000U, 0xFF800000U)] // Row 9: -infinity unchanged
    public void DocumentedRowsMatchExpectedBits(uint inputBits, uint expectedBits)
    {
        var input = BitConverter.UInt32BitsToSingle(inputBits);
        var actual = CudaCalls.__float_to_tf32(input);
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(actual));
    }

    [Theory]
    [InlineData(0x7FC00000U)] // Row 10: quiet NaN
    [InlineData(0x7F800001U)] // Row 10: signaling NaN with low bit set
    public void NaNInputsRemainNaN(uint inputBits)
    {
        var input = BitConverter.UInt32BitsToSingle(inputBits);
        var actual = CudaCalls.__float_to_tf32(input);
        Assert.True(float.IsNaN(actual));
    }

    [Fact]
    public void AllBoundaryPatternsMatchNearestEven()
    {
        uint[] lows = [0x0000U, 0x0FFFU, 0x1000U, 0x1001U, 0x1FFFU];
        const uint UpperCount = 1U << 19;
        for (var upper = 0U; upper < UpperCount; upper++)
        {
            foreach (var low in lows)
            {
                var bits = (upper << 13) | low;
                var input = BitConverter.UInt32BitsToSingle(bits);
                var actual = CudaCalls.__float_to_tf32(input);
                var actualBits = BitConverter.SingleToUInt32Bits(actual);
                var absBits = bits & 0x7FFFFFFFU;
                if (absBits > 0x7F800000U)
                {
                    Assert.True(float.IsNaN(actual), $"Expected NaN for 0x{bits:X8}, got 0x{actualBits:X8}");
                    continue;
                }

                if (absBits == 0x7F800000U)
                {
                    Assert.Equal(bits, actualBits);
                    continue;
                }

                var roundUp = low > 0x1000U || (low == 0x1000U && (upper & 1U) != 0U);
                var expectedBits = (roundUp ? upper + 1U : upper) << 13;
                Assert.True(
                    expectedBits == actualBits,
                    $"Input 0x{bits:X8}: expected 0x{expectedBits:X8}, got 0x{actualBits:X8}");
            }
        }
    }

    [Fact]
    public void DefaultAndFloatingPointConstructorsRoundNearestEvenWithoutDoubleRounding()
    {
        Assert.Equal(0x00000000U, new Tf32()._bits);
        Assert.Equal(0x3FC00000U, new Tf32((Half)1.5f)._bits);
        Assert.Equal(0x80000000U, new Tf32(Half.NegativeZero)._bits);
        Assert.True(float.IsNaN((float)new Tf32(Half.NaN)));

        var bf = BFloat16.FromSingle(1.5f);
        Assert.Equal(0x3FC00000U, new Tf32(bf)._bits);
        Assert.Equal(0x80000000U, new Tf32(new BFloat16(0x8000))._bits);
        Assert.True(float.IsNaN((float)new Tf32(new BFloat16(0x7FC0))));

        Assert.Equal(0x3F800000U, new Tf32(BitConverter.UInt32BitsToSingle(0x3F801000U))._bits);
        Assert.Equal(0x3F802000U, new Tf32(BitConverter.UInt32BitsToSingle(0x3F801001U))._bits);
        Assert.True(float.IsNaN((float)new Tf32(BitConverter.UInt32BitsToSingle(0x7F800001U))));

        // 1 + 2^-11 + 2^-25: double rounds directly UP to 1 + 2^-10 (0x3F802000); double-rounding via float gives 0x3F800000.
        var doubleAboveTie = BitConverter.UInt64BitsToDouble(0x3FF0020008000000UL);
        Assert.Equal(0x3F802000U, new Tf32(doubleAboveTie)._bits);

        // Exact halfway tie in double (1 + 2^-11) rounds to even (1.0).
        var doubleTie = BitConverter.UInt64BitsToDouble(0x3FF0020000000000UL);
        Assert.Equal(0x3F800000U, new Tf32(doubleTie)._bits);

        // Subnormal boundary: 2^-137 (exact halfway between 0 and smallest TF32 subnormal 2^-136) ties to 0; above rounds to 2^-136.
        var subHalf = BitConverter.UInt64BitsToDouble(0x3760000000000000UL);
        var subAbove = BitConverter.UInt64BitsToDouble(0x3760000000000001UL);
        Assert.Equal(0x00000000U, new Tf32(subHalf)._bits);
        Assert.Equal(0x00002000U, new Tf32(subAbove)._bits);

        // Exact halfway carry out of largest subnormal (1023.5 * 2^-136) to smallest normal (2^-126 = 0x00800000).
        var subCarry = BitConverter.UInt64BitsToDouble(0x380FFC0000000000UL);
        Assert.Equal(0x00800000U, new Tf32(subCarry)._bits);
        Assert.Equal(0x7F800000U, new Tf32(double.PositiveInfinity)._bits);
        Assert.Equal(0xFF800000U, new Tf32(double.NegativeInfinity)._bits);
        Assert.Equal(0x80000000U, new Tf32(-0.0)._bits);
        Assert.Equal(0x80000000U, new Tf32(-double.Epsilon)._bits);
        Assert.True(float.IsNaN((float)new Tf32(double.NaN)));
    }

    [Fact]
    public void IntegerConstructorsRoundNearestEvenWithoutDoubleRounding()
    {
        Assert.Equal(0x00000000U, new Tf32((short)0)._bits);
        Assert.Equal(0xC5000000U, new Tf32((short)-2049)._bits); // -2049 ties to even -2048
        Assert.Equal(0x45004000U, new Tf32((ushort)2051)._bits); // 2051 ties to even 2052

        // 2^24 + 2^13 + 1: rounds directly UP to 2^24 + 2^14 (0x4B802000); double-rounding via float gives 0x4B800000.
        const int IntAboveTie = (1 << 24) + (1 << 13) + 1;
        Assert.Equal(0x4B802000U, new Tf32(IntAboveTie)._bits);
        Assert.Equal(0x4B802000U, new Tf32((uint)IntAboveTie)._bits);
        Assert.Equal(0x4B802000U, new Tf32(new CLong(IntAboveTie))._bits);
        Assert.Equal(0x4B802000U, new Tf32(new CULong(IntAboveTie))._bits);
        Assert.Equal(0x4B802000U, new Tf32((long)IntAboveTie)._bits);
        Assert.Equal(0x4B802000U, new Tf32((ulong)IntAboveTie)._bits);

        const long LongAboveTie = (1L << 40) + (1L << 29) + 1L;
        Assert.Equal(0x53802000U, new Tf32(LongAboveTie)._bits);
        Assert.Equal(0xDF000000U, new Tf32(long.MinValue)._bits); // -2^63 exact
        Assert.Equal(0x5F800000U, new Tf32(ulong.MaxValue)._bits); // 2^64 via carry
        Assert.Equal(0x44FFE000U, new Tf32(2047)._bits); // exact 11-bit integer
    }

    [Fact]
    public void ExplicitOperatorsToFloatDoubleHalfBFloat16AndBoolMatchContract()
    {
        var posZero = new Tf32(0f);
        var negZero = new Tf32(-0f);
        var val = new Tf32(1.5f);
        var nan = new Tf32(float.NaN);
        var inf = new Tf32(float.PositiveInfinity);

        Assert.False((bool)posZero);
        Assert.False((bool)negZero);
        Assert.True((bool)val);
        Assert.True((bool)inf);
        Assert.True((bool)nan);

        Assert.Equal(0x3FC00000U, BitConverter.SingleToUInt32Bits((float)val));
        Assert.Equal(0x80000000U, BitConverter.SingleToUInt32Bits((float)negZero));
        Assert.Equal(0x3FF8000000000000UL, BitConverter.DoubleToUInt64Bits((double)val));
        Assert.Equal(0x8000000000000000UL, BitConverter.DoubleToUInt64Bits((double)negZero));
        Assert.Equal((Half)1.5f, (Half)val);
        Assert.Equal(BFloat16.FromSingle(1.5f).Bits, ((BFloat16)val).Bits);
        Assert.Equal(0x3F80U, ((BFloat16)new Tf32(BitConverter.UInt32BitsToSingle(0x3F808000U))).Bits); // tie to even in bfloat16
    }

    [Fact]
    public void ExplicitNarrowIntegerOperatorsTruncateClampAndHandleNaN()
    {
        var fracPos = new Tf32(42.75f);
        var fracNeg = new Tf32(-42.75f);
        var posInf = new Tf32(float.PositiveInfinity);
        var negInf = new Tf32(float.NegativeInfinity);
        var nan = new Tf32(float.NaN);

        Assert.Equal((sbyte)42, (sbyte)fracPos);
        Assert.Equal((sbyte)-42, (sbyte)fracNeg);
        Assert.Equal(sbyte.MaxValue, (sbyte)posInf);
        Assert.Equal(sbyte.MinValue, (sbyte)negInf);
        Assert.Equal((sbyte)0, (sbyte)nan);

        Assert.Equal((byte)42, (byte)fracPos);
        Assert.Equal((byte)0, (byte)fracNeg);
        Assert.Equal(byte.MaxValue, (byte)posInf);
        Assert.Equal((byte)0, (byte)nan);

        Assert.Equal((short)42, (short)fracPos);
        Assert.Equal((short)-42, (short)fracNeg);
        Assert.Equal(short.MaxValue, (short)posInf);
        Assert.Equal(short.MinValue, (short)negInf);
        Assert.Equal((short)0, (short)nan);

        Assert.Equal((ushort)42, (ushort)fracPos);
        Assert.Equal((ushort)0, (ushort)fracNeg);
        Assert.Equal(ushort.MaxValue, (ushort)posInf);
        Assert.Equal((ushort)0, (ushort)nan);
    }

    [Fact]
    public void ExplicitWideIntegerOperatorsTruncateClampAndHandleNaN()
    {
        var fracPos = new Tf32(42.75f);
        var fracNeg = new Tf32(-42.75f);
        var posInf = new Tf32(float.PositiveInfinity);
        var negInf = new Tf32(float.NegativeInfinity);
        var nan = new Tf32(float.NaN);

        Assert.Equal(42, (int)fracPos);
        Assert.Equal(-42, (int)fracNeg);
        Assert.Equal(int.MaxValue, (int)posInf);
        Assert.Equal(int.MinValue, (int)negInf);
        Assert.Equal(0, (int)nan);

        Assert.Equal(42U, (uint)fracPos);
        Assert.Equal(0U, (uint)fracNeg);
        Assert.Equal(uint.MaxValue, (uint)posInf);
        Assert.Equal(0U, (uint)nan);

        Assert.Equal(42L, (long)fracPos);
        Assert.Equal(-42L, (long)fracNeg);
        Assert.Equal(long.MaxValue, (long)posInf);
        Assert.Equal(long.MinValue, (long)negInf);
        Assert.Equal(long.MinValue, (long)nan);

        Assert.Equal(42UL, (ulong)fracPos);
        Assert.Equal(0UL, (ulong)fracNeg);
        Assert.Equal(ulong.MaxValue, (ulong)posInf);
        Assert.Equal(0x8000000000000000UL, (ulong)nan);

        Assert.Equal(new CLong(42), (CLong)fracPos);
        Assert.Equal(new CULong(42), (CULong)fracPos);
        Assert.Equal(Unsafe.SizeOf<CLong>() == sizeof(int) ? new CLong(0) : new CLong(unchecked((nint)long.MinValue)), (CLong)nan);
        Assert.Equal(Unsafe.SizeOf<CULong>() == sizeof(int) ? new CULong(0) : new CULong(unchecked((nuint)0x8000000000000000UL)), (CULong)nan);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AfterByte
    {
        public byte First;
        public Tf32 Value;
    }
}
