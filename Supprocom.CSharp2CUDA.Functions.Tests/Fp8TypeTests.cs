using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Fp8TypeTests
{
    private const BindingFlags DeclaredPublic =
        BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

    [Fact]
    public void AllTwentyOneTypesHaveExpectedCudaNameLayoutAndSurface()
    {
        AssertType<Fp8E4M3>("__nv_fp8_e4m3", 1, 1, 13, 15);
        AssertType<Fp8E5M2>("__nv_fp8_e5m2", 1, 1, 13, 15);
        AssertType<Fp8E8M0>("__nv_fp8_e8m0", 1, 1, 13, 15);
        AssertType<Fp8UE5M3>("__nv_fp8_ue5m3", 1, 1, 13, 15);

        AssertType<Fp8E4M3x2>("__nv_fp8x2_e4m3", 2, 2, 5, 3);
        AssertType<Fp8E5M2x2>("__nv_fp8x2_e5m2", 2, 2, 5, 3);
        AssertType<Fp8E8M0x2>("__nv_fp8x2_e8m0", 2, 2, 5, 3);
        AssertType<Fp8UE5M3x2>("__nv_fp8x2_ue5m3", 2, 2, 5, 3);

        AssertType<Fp8E4M3x4>("__nv_fp8x4_e4m3", 4, 4, 7, 1);
        AssertType<Fp8E5M2x4>("__nv_fp8x4_e5m2", 4, 4, 7, 1);
        AssertType<Fp8E8M0x4>("__nv_fp8x4_e8m0", 4, 4, 7, 1);
        AssertType<Fp8UE5M3x4>("__nv_fp8x4_ue5m3", 4, 4, 7, 1);

        AssertType<Fp6E2M3>("__nv_fp6_e2m3", 1, 1, 13, 0);
        AssertType<Fp6E3M2>("__nv_fp6_e3m2", 1, 1, 13, 0);
        AssertType<Fp6E2M3x2>("__nv_fp6x2_e2m3", 2, 2, 5, 0);
        AssertType<Fp6E3M2x2>("__nv_fp6x2_e3m2", 2, 2, 5, 0);
        AssertType<Fp6E2M3x4>("__nv_fp6x4_e2m3", 4, 4, 7, 0);
        AssertType<Fp6E3M2x4>("__nv_fp6x4_e3m2", 4, 4, 7, 0);

        AssertType<Fp4E2M1>("__nv_fp4_e2m1", 1, 1, 13, 0);
        AssertType<Fp4E2M1x2>("__nv_fp4x2_e2m1", 1, 1, 5, 0);
        AssertType<Fp4E2M1x4>("__nv_fp4x4_e2m1", 2, 2, 7, 0);
    }

    [Fact]
    public void DocumentedEncodingRowsMatchExpectedBits()
    {
        // Rows 1-5: E4M3 tie-to-even, direct double/float rounding, subnormals, negative zero.
        Assert.Equal((byte)0x38, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(1.0625f)));
        Assert.Equal((byte)0x39, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(BitConverter.Int64BitsToDouble(0x3FF1000000400000))));
        Assert.Equal((byte)0x39, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((float)(1.0625 + BitConverter.Int64BitsToDouble(0x3EB0000000000000)))));
        Assert.Equal((byte)0x01, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(BitConverter.Int32BitsToSingle(0x3B000000)))); // 2^-9
        Assert.Equal((byte)0x00, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(BitConverter.Int32BitsToSingle(0x3A800000)))); // 2^-10
        Assert.Equal((byte)0x02, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(3f * BitConverter.Int32BitsToSingle(0x3A800000)))); // 3*2^-10
        Assert.Equal((byte)0x80, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(-0.0f)));

        // Rows 6, 6a, 7: infinities and overflow saturate in constructors.
        Assert.Equal((byte)0x7E, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(float.PositiveInfinity)));
        Assert.Equal((byte)0xFE, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(float.NegativeInfinity)));
        Assert.Equal((byte)0x7B, Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2(float.PositiveInfinity)));
        Assert.Equal((byte)0xFB, Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2(float.NegativeInfinity)));
        Assert.Equal((byte)0x7B, Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2(61440f)));

        // Rows 8-12: UE5M3, E8M0, FP6/FP4 NaN.
        Assert.Equal((byte)0x80, Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3(-2f)));
        Assert.Equal((byte)0xFE, Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3(130000f)));
        Assert.Equal((byte)0x81, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0(3f)));
        Assert.Equal((byte)0x7E, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0(0.5f)));
        Assert.Equal((byte)0x00, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0(0f)));
        Assert.Equal((byte)0xBC, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0((1L << 60) + 1)));
        Assert.Equal((byte)0x1F, Unsafe.BitCast<Fp6E2M3, byte>(new Fp6E2M3(float.NaN)));
        Assert.Equal((byte)0x07, Unsafe.BitCast<Fp4E2M1, byte>(new Fp4E2M1(float.NaN)));

        // Rows 13-15: packed layouts (x lowest).
        Assert.Equal((byte)0xF2, Unsafe.BitCast<Fp4E2M1x2, byte>(new Fp4E2M1x2(new float2 { x = 1f, y = -6f })));
        Assert.Equal(0x7E44C038U, Unsafe.BitCast<Fp8E4M3x4, uint>(new Fp8E4M3x4(new float4 { x = 1f, y = -2f, z = 3f, w = 448f })));
        Assert.Equal(0x1F143008U, Unsafe.BitCast<Fp6E2M3x4, uint>(new Fp6E2M3x4(new float4 { x = 1f, y = -2f, z = 3f, w = 7.5f })));
    }

    [Fact]
    public void DocumentedDecodingRowsMatchExpectedValues()
    {
        // Row 16: E4M3 78, 01, 7F.
        Assert.Equal(256f, (float)Unsafe.BitCast<byte, Fp8E4M3>(0x78));
        Assert.Equal(BitConverter.Int32BitsToSingle(0x3B000000), (float)Unsafe.BitCast<byte, Fp8E4M3>(0x01));
        Assert.True(float.IsNaN((float)Unsafe.BitCast<byte, Fp8E4M3>(0x7F)));

        // Row 17: E5M2 7C, 7B.
        Assert.Equal(float.PositiveInfinity, (float)Unsafe.BitCast<byte, Fp8E5M2>(0x7C));
        Assert.Equal(57344f, (float)Unsafe.BitCast<byte, Fp8E5M2>(0x7B));

        // Row 18: UE5M3 80, FE.
        Assert.Equal(2f, (float)Unsafe.BitCast<byte, Fp8UE5M3>(0x80));
        Assert.Equal(114688f, (float)Unsafe.BitCast<byte, Fp8UE5M3>(0xFE));

        // Row 19: UE5M3 to Half F7, F8.
        Assert.Equal((ushort)0x7B80, BitConverter.HalfToUInt16Bits((Half)Unsafe.BitCast<byte, Fp8UE5M3>(0xF7)));
        Assert.Equal((ushort)0x7C00, BitConverter.HalfToUInt16Bits((Half)Unsafe.BitCast<byte, Fp8UE5M3>(0xF8)));
    }

    [Fact]
    public void DecodeAll256Fp8E4M3CodesAndRoundTrip()
    {
        for (var code = 0; code <= byte.MaxValue; code++)
        {
            var value = Unsafe.BitCast<byte, Fp8E4M3>((byte)code);
            var expected = SmallFloatRef.Decode(SmallFloatRef.E4M3, (byte)code);
            AssertFp8Conversions(
                expected,
                (float)value,
                (double)value,
                (Half)value,
                (BFloat16)value,
                (bool)value,
                (sbyte)value,
                (byte)value,
                (short)value,
                (ushort)value,
                (int)value,
                (uint)value,
                (CLong)value,
                (CULong)value,
                (long)value,
                (ulong)value);
            AssertRoundTrip(
                (byte)code,
                expected,
                Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((float)value)),
                Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((double)value)),
                Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((BFloat16)value)),
                static b => (b & 0x7F) == 0x7F);
        }
    }

    [Fact]
    public void DecodeAll256Fp8E5M2CodesAndRoundTrip()
    {
        for (var code = 0; code <= byte.MaxValue; code++)
        {
            var value = Unsafe.BitCast<byte, Fp8E5M2>((byte)code);
            var expected = SmallFloatRef.Decode(SmallFloatRef.E5M2, (byte)code);
            AssertFp8Conversions(
                expected,
                (float)value,
                (double)value,
                (Half)value,
                (BFloat16)value,
                (bool)value,
                (sbyte)value,
                (byte)value,
                (short)value,
                (ushort)value,
                (int)value,
                (uint)value,
                (CLong)value,
                (CULong)value,
                (long)value,
                (ulong)value);

            // Note: E5M2 infinities (7C, FC) saturate to largest finite (7B, FB) in converting constructors.
            var rtExpected = expected.IsInf ? (expected.Negative ? (byte)0xFB : (byte)0x7B) : (byte)code;
            AssertRoundTrip(
                rtExpected,
                expected,
                Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2((float)value)),
                Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2((double)value)),
                Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2((BFloat16)value)),
                static b => (b & 0x7F) > 0x7C);
        }
    }

    [Fact]
    public void DecodeAll256Fp8UE5M3CodesAndRoundTrip()
    {
        for (var code = 0; code <= byte.MaxValue; code++)
        {
            var value = Unsafe.BitCast<byte, Fp8UE5M3>((byte)code);
            var expected = SmallFloatRef.Decode(SmallFloatRef.UE5M3, (byte)code);
            AssertFp8Conversions(
                expected,
                (float)value,
                (double)value,
                (Half)value,
                (BFloat16)value,
                (bool)value,
                (sbyte)value,
                (byte)value,
                (short)value,
                (ushort)value,
                (int)value,
                (uint)value,
                (CLong)value,
                (CULong)value,
                (long)value,
                (ulong)value);
            AssertRoundTrip(
                (byte)code,
                expected,
                Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3((float)value)),
                Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3((double)value)),
                Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3((BFloat16)value)),
                static b => b == 0xFF);
        }
    }

    [Fact]
    public void DecodeAll256Fp8E8M0CodesAndRoundTrip()
    {
        for (var code = 0; code <= byte.MaxValue; code++)
        {
            var value = Unsafe.BitCast<byte, Fp8E8M0>((byte)code);
            var expected = SmallFloatRef.DecodeE8M0((byte)code);
            AssertFp8Conversions(
                expected,
                (float)value,
                (double)value,
                (Half)value,
                (BFloat16)value,
                (bool)value,
                (sbyte)value,
                (byte)value,
                (short)value,
                (ushort)value,
                (int)value,
                (uint)value,
                (CLong)value,
                (CULong)value,
                (long)value,
                (ulong)value);
            AssertRoundTrip(
                (byte)code,
                expected,
                Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0((float)value)),
                Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0((double)value)),
                Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0((BFloat16)value)),
                static b => b == 0xFF);
        }
    }

    [Fact]
    public void DecodeAllFp6AndFp4CodesThroughDoubleConstructor()
    {
        for (var code = 0; code < 64; code++)
        {
            var e2m3Val = SmallFloatRef.ToDoubleExact(SmallFloatRef.Decode(SmallFloatRef.E2M3, (byte)code));
            var e2m3Encoded = Unsafe.BitCast<Fp6E2M3, byte>(new Fp6E2M3(e2m3Val));
            Assert.Equal((byte)code, e2m3Encoded);
            Assert.Equal(0, e2m3Encoded & 0xC0);

            var e3m2Val = SmallFloatRef.ToDoubleExact(SmallFloatRef.Decode(SmallFloatRef.E3M2, (byte)code));
            var e3m2Encoded = Unsafe.BitCast<Fp6E3M2, byte>(new Fp6E3M2(e3m2Val));
            Assert.Equal((byte)code, e3m2Encoded);
            Assert.Equal(0, e3m2Encoded & 0xC0);
        }

        for (var code = 0; code < 16; code++)
        {
            var e2m1Val = SmallFloatRef.ToDoubleExact(SmallFloatRef.Decode(SmallFloatRef.E2M1, (byte)code));
            var e2m1Encoded = Unsafe.BitCast<Fp4E2M1, byte>(new Fp4E2M1(e2m1Val));
            Assert.Equal((byte)code, e2m1Encoded);
            Assert.Equal(0, e2m1Encoded & 0xF0);
        }
    }

    [Fact]
    public void DefaultAndIntegerConstructorsWork()
    {
        Assert.Equal((byte)0, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp8E5M2, byte>(new Fp8E5M2()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3()));
        Assert.Equal((ushort)0, Unsafe.BitCast<Fp8E4M3x2, ushort>(new Fp8E4M3x2()));
        Assert.Equal(0U, Unsafe.BitCast<Fp8E4M3x4, uint>(new Fp8E4M3x4()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp6E2M3, byte>(new Fp6E2M3()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp6E3M2, byte>(new Fp6E3M2()));
        Assert.Equal((ushort)0, Unsafe.BitCast<Fp6E2M3x2, ushort>(new Fp6E2M3x2()));
        Assert.Equal(0U, Unsafe.BitCast<Fp6E2M3x4, uint>(new Fp6E2M3x4()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp4E2M1, byte>(new Fp4E2M1()));
        Assert.Equal((byte)0, Unsafe.BitCast<Fp4E2M1x2, byte>(new Fp4E2M1x2()));
        Assert.Equal((ushort)0, Unsafe.BitCast<Fp4E2M1x4, ushort>(new Fp4E2M1x4()));

        // Integer constructors incl. CLong/CULong/long.MinValue/ulong.MaxValue and UE5M3 negative int.
        Assert.Equal((byte)0x38, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((short)1)));
        Assert.Equal((byte)0x40, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((ushort)2)));
        Assert.Equal((byte)0xC0, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(-2)));
        Assert.Equal((byte)0x44, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(3U)));
        Assert.Equal((byte)0x7E, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(new CLong(1000))));
        Assert.Equal((byte)0x7E, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(new CULong(1000U))));
        Assert.Equal((byte)0xFE, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(long.MinValue)));
        Assert.Equal((byte)0x7E, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(ulong.MaxValue)));
        Assert.Equal((byte)0x80, Unsafe.BitCast<Fp8UE5M3, byte>(new Fp8UE5M3(-2)));
        Assert.Equal((byte)0xBE, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0(long.MinValue))); // 2^63 -> 63 + 127 = 190 = 0xBE
        Assert.Equal((byte)0xBF, Unsafe.BitCast<Fp8E8M0, byte>(new Fp8E8M0(ulong.MaxValue))); // 2^64 -> 64 + 127 = 191 = 0xBF
        Assert.Equal((byte)0x38, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3((Half)1f)));
        Assert.Equal((byte)0x38, Unsafe.BitCast<Fp8E4M3, byte>(new Fp8E4M3(BFloat16.FromSingle(1f))));
    }

    [Fact]
    public void VectorConstructorsAndOperatorsWork()
    {
        var hPair = new Half2((Half)1f, (Half)(-2f));
        var hPairHi = new Half2((Half)3f, (Half)448f);
        var bfPair = new BFloat16x2(BFloat16.FromSingle(3f), BFloat16.FromSingle(448f));
        var fp8x2 = new Fp8E4M3x2(hPair);
        Assert.Equal((ushort)0xC038, Unsafe.BitCast<Fp8E4M3x2, ushort>(fp8x2));
        Assert.Equal(hPair, (Half2)fp8x2);
        Assert.Equal(bfPair, (BFloat16x2)new Fp8E4M3x2(bfPair));
        var f2 = (float2)fp8x2;
        Assert.Equal(1f, f2.x);
        Assert.Equal(-2f, f2.y);

        var d4 = new double4 { x = 1.0, y = -2.0, z = 3.0, w = 448.0 };
        var d4a16 = new double4_16a { x = 1.0, y = -2.0, z = 3.0, w = 448.0 };
        var d4a32 = new double4_32a { x = 1.0, y = -2.0, z = 3.0, w = 448.0 };
        Assert.Equal(0x7E44C038U, Unsafe.BitCast<Fp8E4M3x4, uint>(new Fp8E4M3x4(hPair, hPairHi)));
        Assert.Equal(0x7E44C038U, Unsafe.BitCast<Fp8E4M3x4, uint>(new Fp8E4M3x4(d4)));
        Assert.Equal(0x7E44C038U, Unsafe.BitCast<Fp8E4M3x4, uint>(new Fp8E4M3x4(d4a16)));
        Assert.Equal(0x7E44C038U, Unsafe.BitCast<Fp8E4M3x4, uint>(new Fp8E4M3x4(d4a32)));
        var f4 = (float4)new Fp8E4M3x4(d4);
        Assert.Equal((1f, -2f, 3f, 448f), (f4.x, f4.y, f4.z, f4.w));

        Assert.Equal((ushort)0x71F2, Unsafe.BitCast<Fp4E2M1x4, ushort>(new Fp4E2M1x4(new double4 { x = 1.0, y = -6.0, z = 0.5, w = 6.0 })));
        Assert.Equal((ushort)0x71F2, Unsafe.BitCast<Fp4E2M1x4, ushort>(new Fp4E2M1x4(new double4_16a { x = 1.0, y = -6.0, z = 0.5, w = 6.0 })));
        Assert.Equal((ushort)0x71F2, Unsafe.BitCast<Fp4E2M1x4, ushort>(new Fp4E2M1x4(new double4_32a { x = 1.0, y = -6.0, z = 0.5, w = 6.0 })));
        Assert.Equal((ushort)0x3008, Unsafe.BitCast<Fp6E2M3x2, ushort>(new Fp6E2M3x2(new double2 { x = 1.0, y = -2.0 })));
        Assert.Equal((ushort)0x300C, Unsafe.BitCast<Fp6E3M2x2, ushort>(new Fp6E3M2x2(new double2 { x = 1.0, y = -2.0 })));
        Assert.Equal(0x1F143008U, Unsafe.BitCast<Fp6E2M3x4, uint>(new Fp6E2M3x4(new double4_16a { x = 1.0, y = -2.0, z = 3.0, w = 7.5 })));
        Assert.Equal(0x1F14300CU, Unsafe.BitCast<Fp6E3M2x4, uint>(new Fp6E3M2x4(new double4_32a { x = 1.0, y = -2.0, z = 4.0, w = 28.0 })));
    }

    private static void AssertType<T>(string cudaName, int size, int align, int expectedCtors, int expectedExplicitOps)
        where T : struct
    {
        var type = typeof(T);
        Assert.Equal(cudaName, type.GetCustomAttribute<CudaNameAttribute>()?.Name);
        Assert.Equal(size, Unsafe.SizeOf<T>());

        var probe = default(AfterByte<T>);
        var offset = (int)Unsafe.ByteOffset(ref Unsafe.As<AfterByte<T>, byte>(ref probe), ref Unsafe.As<T, byte>(ref probe.Value));
        Assert.Equal(align, offset);

        Assert.Empty(type.GetFields(DeclaredPublic));
        Assert.Empty(type.GetProperties(DeclaredPublic));
        Assert.Equal(expectedCtors, type.GetConstructors(DeclaredPublic).Length);

        var nonPublicFields = type.GetFields(BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly);
        Assert.Collection(nonPublicFields, field => Assert.True(field.IsAssembly));

        var methods = type.GetMethods(DeclaredPublic);
        Assert.DoesNotContain(methods, m => string.Equals(m.Name, "op_Implicit", StringComparison.Ordinal));
        Assert.Equal(expectedExplicitOps, methods.Count(m => string.Equals(m.Name, "op_Explicit", StringComparison.Ordinal)));
        Assert.DoesNotContain(methods, m =>
            !m.IsSpecialName
            && m.GetBaseDefinition().DeclaringType == type
            && !m.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false)
            && !(string.Equals(m.Name, nameof(Equals), StringComparison.Ordinal)
                && m.GetParameters() is [var other]
                && other.ParameterType == type));
    }

    private static void AssertFp8Conversions(
        SmallFloatRef.ExactNum expected,
        float f,
        double d,
        Half h,
        BFloat16 bf,
        bool b,
        sbyte i8,
        byte u8,
        short i16,
        ushort u16,
        int i32,
        uint u32,
        CLong cl,
        CULong cul,
        long i64,
        ulong u64)
    {
        var expectedDouble = SmallFloatRef.ToDoubleExact(expected);
        if (expected.IsNaN)
        {
            Assert.True(float.IsNaN(f));
            Assert.True(double.IsNaN(d));
            Assert.True(Half.IsNaN(h));
            Assert.True(float.IsNaN((float)bf));
            Assert.True(b);
            Assert.Equal((sbyte)0, i8);
            Assert.Equal((byte)0, u8);
            Assert.Equal((short)0, i16);
            Assert.Equal((ushort)0, u16);
            Assert.Equal(0, i32);
            Assert.Equal(0U, u32);
            Assert.Equal(long.MinValue, i64);
            Assert.Equal(0x8000_0000_0000_0000UL, u64);
            Assert.Equal(Unsafe.SizeOf<CLong>() == 4 ? (nint)0 : unchecked((nint)long.MinValue), cl.Value);
            Assert.Equal(Unsafe.SizeOf<CULong>() == 4 ? (nuint)0 : unchecked((nuint)0x8000_0000_0000_0000UL), cul.Value);
            return;
        }

        Assert.Equal(BitConverter.SingleToUInt32Bits((float)expectedDouble), BitConverter.SingleToUInt32Bits(f));
        Assert.Equal(BitConverter.DoubleToUInt64Bits(expectedDouble), BitConverter.DoubleToUInt64Bits(d));
        Assert.Equal(SmallFloatRef.ToHalfBitsNearestEven(expected), BitConverter.HalfToUInt16Bits(h));
        Assert.Equal(SmallFloatRef.ToBFloat16BitsNearestEven(expected), bf.Bits);
        Assert.Equal(expected.IsInf || !expected.Numerator.IsZero, b);
        Assert.Equal((sbyte)ClampSigned(expected, sbyte.MinValue, sbyte.MaxValue), i8);
        Assert.Equal((byte)ClampUnsigned(expected, byte.MaxValue), u8);
        Assert.Equal((short)ClampSigned(expected, short.MinValue, short.MaxValue), i16);
        Assert.Equal((ushort)ClampUnsigned(expected, ushort.MaxValue), u16);
        Assert.Equal((int)ClampSigned(expected, int.MinValue, int.MaxValue), i32);
        Assert.Equal((uint)ClampUnsigned(expected, uint.MaxValue), u32);
        Assert.Equal((long)ClampSigned(expected, long.MinValue, long.MaxValue), i64);
        Assert.Equal((ulong)ClampUnsigned(expected, ulong.MaxValue), u64);
        Assert.Equal(Unsafe.SizeOf<CLong>() == 4 ? (nint)i32 : (nint)i64, cl.Value);
        Assert.Equal(Unsafe.SizeOf<CULong>() == 4 ? (nuint)u32 : (nuint)u64, cul.Value);
    }

    private static void AssertRoundTrip(
        byte expectedCode,
        SmallFloatRef.ExactNum expected,
        byte fromFloat,
        byte fromDouble,
        byte fromBFloat16,
        Func<byte, bool> isNanCode)
    {
        if (expected.IsNaN)
        {
            Assert.True(isNanCode(fromFloat));
            Assert.True(isNanCode(fromDouble));
            Assert.True(isNanCode(fromBFloat16));
            return;
        }

        Assert.Equal(expectedCode, fromFloat);
        Assert.Equal(expectedCode, fromDouble);
        Assert.Equal(expectedCode, fromBFloat16);
    }

    private static BigInteger ClampSigned(SmallFloatRef.ExactNum x, long min, long max)
    {
        if (x.IsInf)
        {
            return x.Negative ? min : max;
        }

        var t = SmallFloatRef.TruncateTowardZero(x);
        return t < min ? min : t > max ? max : t;
    }

    private static BigInteger ClampUnsigned(SmallFloatRef.ExactNum x, ulong max)
    {
        if (x.IsInf)
        {
            return x.Negative ? BigInteger.Zero : max;
        }

        var t = SmallFloatRef.TruncateTowardZero(x);
        return t < 0 ? BigInteger.Zero : t > max ? max : t;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AfterByte<T>
        where T : struct
    {
        public byte Leading;
        public T Value;
    }
}
