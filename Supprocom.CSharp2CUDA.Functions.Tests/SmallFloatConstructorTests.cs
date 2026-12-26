using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatConstructorTests
{
    [Fact]
    public void BFloat16ConvertingConstructorsRoundOnceFromExactSource()
    {
        var d = 1.0 + Math.ScaleB(1.0, -8) + Math.ScaleB(1.0, -40);
        Assert.Equal((ushort)0x3F81, ((BFloat16)d).Bits);

        Assert.Equal((ushort)0x4B81, ((BFloat16)16842753).Bits);
        Assert.Equal((ushort)0x4B81, ((BFloat16)16842753u).Bits);

        var bigSigned = (1L << 60) + (1L << 52) + 1L;
        Assert.Equal((ushort)0x5D81, ((BFloat16)bigSigned).Bits);
        Assert.Equal((ushort)0x5D81, ((BFloat16)(ulong)bigSigned).Bits);

        Assert.Equal((ushort)0x4780, ((BFloat16)(ushort)65535).Bits);
        Assert.Equal((ushort)0x4380, ((BFloat16)(short)257).Bits);

        Assert.Equal((ushort)0x3F80, ((BFloat16)BitConverter.UInt16BitsToHalf(0x3C04)).Bits);
        Assert.Equal((ushort)0x3F82, ((BFloat16)BitConverter.UInt16BitsToHalf(0x3C0C)).Bits);

        Assert.Equal((ushort)0xDF00, ((BFloat16)long.MinValue).Bits);
        Assert.Equal((ushort)0xCF00, ((BFloat16)int.MinValue).Bits);
        Assert.Equal((ushort)0x5F80, ((BFloat16)ulong.MaxValue).Bits);
        Assert.Equal((ushort)0x5F00, ((BFloat16)long.MaxValue).Bits);
        Assert.Equal((ushort)0x8000, ((BFloat16)(-0.0)).Bits);
        Assert.Equal((ushort)0x0000, ((BFloat16)double.Epsilon).Bits);
        Assert.Equal((ushort)0x0000, ((BFloat16)Math.ScaleB(1.0, -134)).Bits);
        Assert.Equal((ushort)0x0001, ((BFloat16)(Math.ScaleB(1.0, -134) + Math.ScaleB(1.0, -180))).Bits);
        Assert.Equal((ushort)0x7F80, ((BFloat16)double.MaxValue).Bits);
        Assert.Equal((ushort)0xFF80, ((BFloat16)double.NegativeInfinity).Bits);
        Assert.True(float.IsNaN((BFloat16)double.NaN));
    }

    [Fact]
    public void BFloat16ConversionsToFloatHalfBoolAndIntegersMatchRows()
    {
        float implicitFloat = new BFloat16(0x0001);
        Assert.Equal(0x00010000u, BitConverter.SingleToUInt32Bits(implicitFloat));
        double chainedDouble = new BFloat16(0x3F80);
        Assert.Equal(1.0, chainedDouble);
        Assert.Equal(2.0, new BFloat16(0x3F80) + 1.0);

        Assert.Equal((ushort)0x7C00, BitConverter.HalfToUInt16Bits((Half)new BFloat16(0x4780)));
        Assert.False((bool)new BFloat16(0x8000));
        Assert.False((bool)new BFloat16(0x0000));
        Assert.True((bool)new BFloat16(0x7FC0));
        Assert.True((bool)new BFloat16(0x0001));

        Assert.Equal(2147483647, (int)new BFloat16(0x7F7F));
        Assert.Equal((byte)0, (byte)new BFloat16(0xC020));
        Assert.Equal(long.MinValue, (long)new BFloat16(0x7FC0));
        Assert.Equal(0x8000_0000_0000_0000UL, (ulong)new BFloat16(0x7FC0));
        Assert.Equal(0, (int)new BFloat16(0x7FC0));
        Assert.Equal(0u, (uint)new BFloat16(0x7FC0));
        Assert.Equal((sbyte)0, (sbyte)new BFloat16(0x7FC0));
        Assert.Equal((byte)0, (byte)new BFloat16(0x7FC0));
        Assert.Equal((short)0, (short)new BFloat16(0x7FC0));
        Assert.Equal((ushort)0, (ushort)new BFloat16(0x7FC0));
    }

    [Fact]
    public void RawAndPairConstructorsAndConversionsPreserveBits()
    {
        var bfOriginal = new BFloat16(0x7F81);
        var bfRaw = (__nv_bfloat16_raw)bfOriginal;
        Assert.Equal((ushort)0x7F81, bfRaw.x);
        Assert.Equal((ushort)0x7F81, new BFloat16(bfRaw).Bits);
        Assert.Equal((ushort)0x7F81, ((BFloat16)bfRaw).Bits);

        var bfPair = new BFloat16x2(new BFloat16(0x3F80), new BFloat16(0x7F81));
        var bfPairRaw = (__nv_bfloat162_raw)bfPair;
        Assert.Equal((ushort)0x3F80, bfPairRaw.x);
        Assert.Equal((ushort)0x7F81, bfPairRaw.y);
        Assert.Equal((ushort)0x3F80, new BFloat16x2(bfPairRaw).x.Bits);
        Assert.Equal((ushort)0x7F81, ((BFloat16x2)bfPairRaw).y.Bits);

        var hPair = new Half2(BitConverter.UInt16BitsToHalf(0x3C00), BitConverter.UInt16BitsToHalf(0x4000));
        var hPairRaw = (__half2_raw)hPair;
        Assert.Equal((ushort)0x3C00, hPairRaw.x);
        Assert.Equal((ushort)0x4000, hPairRaw.y);
        Assert.Equal((ushort)0x3C00, BitConverter.HalfToUInt16Bits(new Half2(hPairRaw).x));
        Assert.Equal((ushort)0x4000, BitConverter.HalfToUInt16Bits(((Half2)hPairRaw).y));

        var hOriginal = BitConverter.UInt16BitsToHalf(0x7D01);
        var hRaw = (__half_raw)hOriginal;
        Assert.Equal((ushort)0x7D01, hRaw.x);
        Assert.Equal((ushort)0x7D01, BitConverter.HalfToUInt16Bits((Half)hRaw));
    }

    [Fact]
    public void SystemHalfCastsMatchDocumentedRows()
    {
        var d = 1.0 + Math.ScaleB(1.0, -11) + Math.ScaleB(1.0, -40);
        Assert.Equal((ushort)0x3C01, BitConverter.HalfToUInt16Bits((Half)d));
        Assert.Equal((ushort)0x7C00, BitConverter.HalfToUInt16Bits((Half)16842753));
        Assert.Equal(0x33800000u, BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf(0x0001)));
    }

    [Fact]
    public void AllSmallIntegersAndHalfValuesRoundCorrectlyToBFloat16()
    {
        for (int i = sbyte.MinValue; i <= sbyte.MaxValue; i++)
        {
            Assert.Equal(RefBFloat16FromInt(i), ((BFloat16)(sbyte)i).Bits);
        }

        for (int i = byte.MinValue; i <= byte.MaxValue; i++)
        {
            Assert.Equal(RefBFloat16FromInt(i), ((BFloat16)(byte)i).Bits);
        }

        for (int i = short.MinValue; i <= short.MaxValue; i++)
        {
            Assert.Equal(RefBFloat16FromInt(i), ((BFloat16)(short)i).Bits);
        }

        for (int i = ushort.MinValue; i <= ushort.MaxValue; i++)
        {
            Assert.Equal(RefBFloat16FromInt(i), ((BFloat16)(ushort)i).Bits);
        }

        for (var bits = 0; bits <= ushort.MaxValue; bits++)
        {
            var h = BitConverter.UInt16BitsToHalf((ushort)bits);
            Assert.Equal(RefHalfToBFloat16((ushort)bits), ((BFloat16)h).Bits);
        }
    }

    [Fact]
    public void AllBFloat16ValuesConvertCorrectlyToScalars()
    {
        var cLongIsFourBytes = Marshal.SizeOf<CLong>() == sizeof(int);
        for (var bits = 0; bits <= ushort.MaxValue; bits++)
        {
            var bf = new BFloat16((ushort)bits);
            var f = (float)bf;
            Assert.Equal((uint)bits << 16, BitConverter.SingleToUInt32Bits(f));
            Assert.Equal((bits & 0x7FFF) != 0, (bool)bf);
            Assert.Equal(RefToSignedRz(f, sbyte.MinValue, sbyte.MaxValue), (sbyte)bf);
            Assert.Equal(RefToUnsignedRz(f, byte.MaxValue), (byte)bf);
            Assert.Equal(RefToSignedRz(f, short.MinValue, short.MaxValue), (short)bf);
            Assert.Equal(RefToUnsignedRz(f, ushort.MaxValue), (ushort)bf);
            Assert.Equal(RefToSignedRz(f, int.MinValue, int.MaxValue), (int)bf);
            Assert.Equal(RefToUnsignedRz(f, uint.MaxValue), (uint)bf);
            Assert.Equal(RefToInt64Rz(f), (long)bf);
            Assert.Equal(RefToUInt64Rz(f), (ulong)bf);
            Assert.Equal(cLongIsFourBytes ? (nint)(int)bf : (nint)(long)bf, ((CLong)bf).Value);
            Assert.Equal(cLongIsFourBytes ? (nuint)(uint)bf : (nuint)(ulong)bf, ((CULong)bf).Value);

            var hBits = BitConverter.HalfToUInt16Bits((Half)bf);
            var expectedHBits = BitConverter.HalfToUInt16Bits((Half)BitConverter.UInt32BitsToSingle((uint)bits << 16));
            if (float.IsNaN(f))
            {
                Assert.True(Half.IsNaN((Half)bf));
            }
            else
            {
                Assert.Equal(expectedHBits, hBits);
            }
        }
    }

    [Fact]
    public void CLongAndCULongConvertToBFloat16()
    {
        Assert.Equal((ushort)0x4B81, ((BFloat16)new CLong(16842753)).Bits);
        Assert.Equal((ushort)0xCB81, ((BFloat16)new CLong(-16842753)).Bits);
        Assert.Equal((ushort)0x4B81, ((BFloat16)new CULong(16842753u)).Bits);
    }

    [Fact]
    public void ReflectionFindsEveryDocumentedConstructorAndOperator()
    {
        Assert.NotNull(typeof(BFloat16).GetConstructor([typeof(__nv_bfloat16_raw)]));
        Assert.NotNull(typeof(BFloat16x2).GetConstructor([typeof(BFloat16), typeof(BFloat16)]));
        Assert.NotNull(typeof(BFloat16x2).GetConstructor([typeof(__nv_bfloat162_raw)]));
        Assert.NotNull(typeof(Half2).GetConstructor([typeof(Half), typeof(Half)]));
        Assert.NotNull(typeof(Half2).GetConstructor([typeof(__half2_raw)]));

        var bfImplicits = typeof(BFloat16).GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => string.Equals(m.Name, "op_Implicit", StringComparison.Ordinal))
            .Select(m => (m.ReturnType, m.GetParameters()[0].ParameterType))
            .ToArray();
        Assert.Equal([(typeof(float), typeof(BFloat16))], bfImplicits);

        foreach (var type in new[] { typeof(Half2), typeof(BFloat16x2), typeof(__half_raw), typeof(__half2_raw), typeof(__nv_bfloat16_raw), typeof(__nv_bfloat162_raw) })
        {
            Assert.DoesNotContain(
                type.GetMethods(BindingFlags.Public | BindingFlags.Static),
                m => string.Equals(m.Name, "op_Implicit", StringComparison.Ordinal));
        }

        AssertOperatorsExist(typeof(BFloat16), "op_Explicit", ExpectedBFloat16ExplicitOperators());
        AssertOperatorsExist(typeof(BFloat16x2), "op_Explicit", [(typeof(BFloat16x2), typeof(__nv_bfloat162_raw)), (typeof(__nv_bfloat162_raw), typeof(BFloat16x2))]);
        AssertOperatorsExist(typeof(Half2), "op_Explicit", [(typeof(Half2), typeof(__half2_raw)), (typeof(__half2_raw), typeof(Half2))]);
        AssertOperatorsExist(typeof(__half_raw), "op_Explicit", [(typeof(Half), typeof(__half_raw)), (typeof(__half_raw), typeof(Half))]);

        foreach (var type in new[] { typeof(BFloat16), typeof(Half2), typeof(BFloat16x2) })
        {
            AssertArithmeticAndComparisonOperatorsExist(type);
        }
    }

    private static (Type ReturnType, Type ParamType)[] ExpectedBFloat16ExplicitOperators() =>
    [
        (typeof(BFloat16), typeof(__nv_bfloat16_raw)),
        (typeof(__nv_bfloat16_raw), typeof(BFloat16)),
        (typeof(BFloat16), typeof(float)),
        (typeof(BFloat16), typeof(double)),
        (typeof(BFloat16), typeof(Half)),
        (typeof(Half), typeof(BFloat16)),
        (typeof(BFloat16), typeof(sbyte)),
        (typeof(BFloat16), typeof(byte)),
        (typeof(BFloat16), typeof(short)),
        (typeof(BFloat16), typeof(ushort)),
        (typeof(BFloat16), typeof(int)),
        (typeof(BFloat16), typeof(uint)),
        (typeof(BFloat16), typeof(long)),
        (typeof(BFloat16), typeof(ulong)),
        (typeof(BFloat16), typeof(CLong)),
        (typeof(BFloat16), typeof(CULong)),
        (typeof(bool), typeof(BFloat16)),
        (typeof(sbyte), typeof(BFloat16)),
        (typeof(byte), typeof(BFloat16)),
        (typeof(short), typeof(BFloat16)),
        (typeof(ushort), typeof(BFloat16)),
        (typeof(int), typeof(BFloat16)),
        (typeof(uint), typeof(BFloat16)),
        (typeof(long), typeof(BFloat16)),
        (typeof(ulong), typeof(BFloat16)),
        (typeof(CLong), typeof(BFloat16)),
        (typeof(CULong), typeof(BFloat16)),
    ];

    private static void AssertOperatorsExist(Type owner, string methodName, (Type ReturnType, Type ParamType)[] expected)
    {
        var actual = owner.GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => string.Equals(m.Name, methodName, StringComparison.Ordinal))
            .Select(m => (m.ReturnType, m.GetParameters()[0].ParameterType))
            .ToHashSet();
        foreach (var entry in expected)
        {
            Assert.Contains(entry, actual);
        }
    }

    private static void AssertArithmeticAndComparisonOperatorsExist(Type type)
    {
        string[] unary = ["op_UnaryPlus", "op_UnaryNegation", "op_Increment", "op_Decrement"];
        string[] binary = ["op_Addition", "op_Subtraction", "op_Multiply", "op_Division"];
        string[] compare = ["op_Equality", "op_Inequality", "op_LessThan", "op_LessThanOrEqual", "op_GreaterThan", "op_GreaterThanOrEqual"];

        foreach (var name in unary)
        {
            Assert.NotNull(type.GetMethod(name, BindingFlags.Public | BindingFlags.Static, [type]));
        }

        foreach (var name in binary.Concat(compare))
        {
            Assert.NotNull(type.GetMethod(name, BindingFlags.Public | BindingFlags.Static, [type, type]));
        }
    }

    private static ushort RefBFloat16FromInt(int value)
    {
        if (value == 0)
        {
            return 0;
        }

        var sign = value < 0 ? (ushort)0x8000 : (ushort)0;
        var mag = new BigInteger(Math.Abs(value));
        var bitLen = (int)mag.GetBitLength();
        var exp = bitLen - 1;
        var shift = bitLen - 8;
        if (shift <= 0)
        {
            var sig = (int)(mag << -shift);
            return (ushort)(sign | ((exp + 127) << 7) | (sig - 128));
        }

        var q = mag >> shift;
        var rem = mag & ((BigInteger.One << shift) - 1);
        var half = BigInteger.One << (shift - 1);
        if (rem > half || (rem == half && !q.IsEven))
        {
            q++;
        }

        if (q == 256)
        {
            q >>= 1;
            exp++;
        }

        return (ushort)(sign | ((exp + 127) << 7) | ((int)q - 128));
    }

    private static ushort RefHalfToBFloat16(ushort bits)
    {
        var sign = (ushort)(bits & 0x8000);
        var expField = (bits >> 10) & 0x1F;
        var frac = bits & 0x3FF;
        if (expField == 0x1F)
        {
            return frac == 0 ? (ushort)(sign | 0x7F80) : (ushort)0x7FC0;
        }

        if (expField == 0 && frac == 0)
        {
            return sign;
        }

        var f = (float)BitConverter.UInt16BitsToHalf(bits);
        var fBits = BitConverter.SingleToUInt32Bits(f);
        var lsb = (fBits >> 16) & 1u;
        return (ushort)((fBits + 0x7FFFu + lsb) >> 16);
    }

    private static long RefToSignedRz(float value, long min, long max)
    {
        if (float.IsNaN(value))
        {
            return 0;
        }

        var truncated = Math.Truncate((double)value);
        return truncated <= min ? min : truncated >= max ? max : (long)truncated;
    }

    private static ulong RefToUnsignedRz(float value, ulong max)
    {
        if (float.IsNaN(value))
        {
            return 0;
        }

        var truncated = Math.Truncate((double)value);
        return truncated <= 0 ? 0 : truncated >= max ? max : (ulong)truncated;
    }

    private static long RefToInt64Rz(float value)
    {
        if (float.IsNaN(value))
        {
            return long.MinValue;
        }

        var two63 = -(double)long.MinValue;
        var truncated = Math.Truncate((double)value);
        return truncated <= -two63 ? long.MinValue : truncated >= two63 ? long.MaxValue : (long)truncated;
    }

    private static ulong RefToUInt64Rz(float value)
    {
        if (float.IsNaN(value))
        {
            return 0x8000_0000_0000_0000UL;
        }

        var two64 = 2.0 * -(double)long.MinValue;
        var truncated = Math.Truncate((double)value);
        return truncated <= 0 ? 0 : truncated >= two64 ? ulong.MaxValue : (ulong)truncated;
    }
}
