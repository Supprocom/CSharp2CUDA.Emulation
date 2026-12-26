using System.Reflection;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Fp8ConversionTests
{
    private static readonly cudaRoundMode[] AllRoundModes =
    [
        cudaRoundMode.cudaRoundNearest,
        cudaRoundMode.cudaRoundZero,
        cudaRoundMode.cudaRoundPosInf,
        cudaRoundMode.cudaRoundMinInf,
    ];

    private static readonly __nv_saturation_t[] AllSatModes =
    [
        __nv_saturation_t.__NV_NOSAT,
        __nv_saturation_t.__NV_SATFINITE,
    ];

    [Fact]
    public void AllFiftySixFunctionsAndFourEnumsExistWithExactCudaNames()
    {
        var methods = typeof(CudaCalls).GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => m.Name.StartsWith("__nv_cvt_", StringComparison.Ordinal))
            .ToArray();
        Assert.Equal(56, methods.Length);
        foreach (var method in methods)
        {
            Assert.Equal(method.Name, method.GetCustomAttribute<CudaNameAttribute>()?.Name);
        }

        Assert.Equal("__nv_saturation_t", typeof(__nv_saturation_t).GetCustomAttribute<CudaNameAttribute>()?.Name);
        Assert.Equal("__nv_fp8_interpretation_t", typeof(__nv_fp8_interpretation_t).GetCustomAttribute<CudaNameAttribute>()?.Name);
        Assert.Equal("__nv_fp6_interpretation_t", typeof(__nv_fp6_interpretation_t).GetCustomAttribute<CudaNameAttribute>()?.Name);
        Assert.Equal("__nv_fp4_interpretation_t", typeof(__nv_fp4_interpretation_t).GetCustomAttribute<CudaNameAttribute>()?.Name);
        Assert.Equal(0, (int)__nv_saturation_t.__NV_NOSAT);
        Assert.Equal(1, (int)__nv_saturation_t.__NV_SATFINITE);
        Assert.Equal(0, (int)__nv_fp8_interpretation_t.__NV_E4M3);
        Assert.Equal(1, (int)__nv_fp8_interpretation_t.__NV_E5M2);
        Assert.Equal(0, (int)__nv_fp6_interpretation_t.__NV_E2M3);
        Assert.Equal(1, (int)__nv_fp6_interpretation_t.__NV_E3M2);
        Assert.Equal(0, (int)__nv_fp4_interpretation_t.__NV_E2M1);
    }

    [Fact]
    public void DocumentedFp8RowsMatchExpectedBits()
    {
        const __nv_saturation_t S = __nv_saturation_t.__NV_SATFINITE;
        const __nv_saturation_t N = __nv_saturation_t.__NV_NOSAT;
        const __nv_fp8_interpretation_t E4 = __nv_fp8_interpretation_t.__NV_E4M3;
        const __nv_fp8_interpretation_t E5 = __nv_fp8_interpretation_t.__NV_E5M2;

        // Rows 1-6: FP8 overflow after rounding, double direct rounding, x2 order.
        Assert.Equal((byte)0x7E, CudaCalls.__nv_cvt_float_to_fp8(464f, N, E4));
        Assert.Equal((byte)0x7F, CudaCalls.__nv_cvt_float_to_fp8(465f, N, E4));
        Assert.Equal((byte)0x7E, CudaCalls.__nv_cvt_float_to_fp8(465f, S, E4));
        Assert.Equal((byte)0x7B, CudaCalls.__nv_cvt_float_to_fp8(61439f, N, E5));
        Assert.Equal((byte)0x7C, CudaCalls.__nv_cvt_float_to_fp8(61440f, N, E5));
        Assert.Equal((byte)0x7B, CudaCalls.__nv_cvt_float_to_fp8(61440f, S, E5));
        Assert.Equal((byte)0xFC, CudaCalls.__nv_cvt_float_to_fp8(float.NegativeInfinity, N, E5));
        Assert.Equal((byte)0xFF, CudaCalls.__nv_cvt_float_to_fp8(float.NegativeInfinity, N, E4));
        Assert.Equal((byte)0xFE, CudaCalls.__nv_cvt_float_to_fp8(float.NegativeInfinity, S, E4));
        Assert.Equal((byte)0x39, CudaCalls.__nv_cvt_double_to_fp8(BitConverter.Int64BitsToDouble(0x3FF1000000400000), S, E4));
        Assert.Equal((ushort)0x3A38, CudaCalls.__nv_cvt_double2_to_fp8x2(new double2 { x = 1.0625, y = 1.1875 }, S, E4));

        // Rows 7-11: UE5M3 and E8M0 rounding and overflow.
        Assert.Equal((byte)0x79, CudaCalls.__nv_cvt_float_to_ue5m3(-1.0625f, S, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((byte)0x78, CudaCalls.__nv_cvt_float_to_ue5m3(-1.0625f, S, cudaRoundMode.cudaRoundMinInf));
        Assert.Equal((byte)0xFF, CudaCalls.__nv_cvt_float_to_ue5m3(130000f, N, cudaRoundMode.cudaRoundZero));
        Assert.Equal((byte)0xFE, CudaCalls.__nv_cvt_float_to_ue5m3(130000f, S, cudaRoundMode.cudaRoundZero));
        Assert.Equal((byte)0x80, CudaCalls.__nv_cvt_float_to_e8m0(2.9f, S, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x81, CudaCalls.__nv_cvt_float_to_e8m0(3f, S, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x80, CudaCalls.__nv_cvt_float_to_e8m0(3f, S, cudaRoundMode.cudaRoundZero));
        Assert.Equal((byte)0x81, CudaCalls.__nv_cvt_float_to_e8m0(-3f, S, cudaRoundMode.cudaRoundPosInf));
        var big = BitConverter.Int32BitsToSingle(0x7F200000); // 2^127 * 1.25
        Assert.Equal((byte)0xFE, CudaCalls.__nv_cvt_float_to_e8m0(big, S, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((byte)0xFF, CudaCalls.__nv_cvt_float_to_e8m0(big, N, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((byte)0xFE, CudaCalls.__nv_cvt_float_to_e8m0(big, N, cudaRoundMode.cudaRoundZero));
    }

    [Fact]
    public void DocumentedFp6Fp4AndBackRowsMatchExpectedBits()
    {
        // Rows 12-17: FP6 and FP4 signed rounding, NaN, inf, packing.
        Assert.Equal((byte)0x09, CudaCalls.__nv_cvt_float_to_fp6(1.0625f, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((byte)0x29, CudaCalls.__nv_cvt_float_to_fp6(-1.0625f, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundMinInf));
        Assert.Equal((byte)0x0C, CudaCalls.__nv_cvt_float_to_fp6(1.125f, __nv_fp6_interpretation_t.__NV_E3M2, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x2D, CudaCalls.__nv_cvt_float_to_fp6(-1.125f, __nv_fp6_interpretation_t.__NV_E3M2, cudaRoundMode.cudaRoundMinInf));
        Assert.Equal((byte)0x00, CudaCalls.__nv_cvt_float_to_fp4(0.25f, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x02, CudaCalls.__nv_cvt_float_to_fp4(0.75f, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x0B, CudaCalls.__nv_cvt_float_to_fp4(-1.25f, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundMinInf));
        Assert.Equal((byte)0x07, CudaCalls.__nv_cvt_float_to_fp4(float.NaN, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x3F, CudaCalls.__nv_cvt_float_to_fp6(float.NegativeInfinity, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundZero));
        Assert.Equal((byte)0xF2, CudaCalls.__nv_cvt_float2_to_fp4x2(new float2 { x = 1f, y = -6f }, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));

        // Rows 18-20: back-conversions.
        Assert.Equal((ushort)0x0040, CudaCalls.__nv_cvt_e8m0_to_bf16raw(0x00).x);
        Assert.Equal((ushort)0x7F00, CudaCalls.__nv_cvt_e8m0_to_bf16raw(0xFE).x);
        Assert.Equal((ushort)0x5F00, CudaCalls.__nv_cvt_fp8_to_halfraw(0x7E, __nv_fp8_interpretation_t.__NV_E4M3).x);
        Assert.Equal((ushort)0x1800, CudaCalls.__nv_cvt_fp8_to_halfraw(0x01, __nv_fp8_interpretation_t.__NV_E4M3).x);
        Assert.Equal((ushort)0x7C00, CudaCalls.__nv_cvt_ue5m3_to_halfraw(0xF8).x);
    }

    [Fact]
    public void InvalidEnumValuesUseDocumentedFallbacks()
    {
        var badSat = (__nv_saturation_t)99;
        var badFp8 = (__nv_fp8_interpretation_t)99;
        var badFp6 = (__nv_fp6_interpretation_t)99;
        var badFp4 = (__nv_fp4_interpretation_t)99;
        var badRound = (cudaRoundMode)99;

        Assert.Equal((byte)0x7E, CudaCalls.__nv_cvt_float_to_fp8(500f, badSat, badFp8));
        Assert.Equal((ushort)0x5F00, CudaCalls.__nv_cvt_fp8_to_halfraw(0x7E, badFp8).x);
        Assert.Equal((byte)0x81, CudaCalls.__nv_cvt_float_to_e8m0(2.1f, badSat, badRound)); // PosInf fallback
        Assert.Equal((byte)0x78, CudaCalls.__nv_cvt_float_to_ue5m3(1.0625f, badSat, badRound)); // Nearest fallback
        Assert.Equal((byte)0x08, CudaCalls.__nv_cvt_float_to_fp6(1.0625f, badFp6, badRound)); // E2M3 + Nearest fallback
        Assert.Equal((byte)0x02, CudaCalls.__nv_cvt_float_to_fp4(1.25f, badFp4, badRound)); // E2M1 + Nearest fallback
    }

    [Fact]
    public void ExhaustiveE4M3AllHalfBFloat16AndMidpoints()
    {
        VerifyFp8Format(SmallFloatRef.E4M3, __nv_fp8_interpretation_t.__NV_E4M3);
    }

    [Fact]
    public void ExhaustiveE5M2AllHalfBFloat16AndMidpoints()
    {
        VerifyFp8Format(SmallFloatRef.E5M2, __nv_fp8_interpretation_t.__NV_E5M2);
    }

    [Fact]
    public void ExhaustiveUE5M3AllHalfBFloat16AndMidpoints()
    {
        foreach (var sat in AllSatModes)
        {
            var isSat = sat == __nv_saturation_t.__NV_SATFINITE;
            foreach (var mode in AllRoundModes)
            {
                for (var bits = 0; bits <= ushort.MaxValue; bits++)
                {
                    var h = new __half_raw { x = (ushort)bits };
                    var hExp = SmallFloatRef.Encode(SmallFloatRef.UE5M3, SmallFloatRef.FromHalfBits((ushort)bits), mode, isSat);
                    Assert.Equal(hExp, CudaCalls.__nv_cvt_halfraw_to_ue5m3(h, sat, mode));
                    var hf = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
                    Assert.Equal(hExp, CudaCalls.__nv_cvt_float_to_ue5m3(hf, sat, mode));
                    Assert.Equal(hExp, CudaCalls.__nv_cvt_double_to_ue5m3(hf, sat, mode));

                    var bf = new __nv_bfloat16_raw { x = (ushort)bits };
                    var bfExp = SmallFloatRef.Encode(SmallFloatRef.UE5M3, SmallFloatRef.FromBFloat16Bits((ushort)bits), mode, isSat);
                    Assert.Equal(bfExp, CudaCalls.__nv_cvt_bfloat16raw_to_ue5m3(bf, sat, mode));
                }

                VerifyMidpoints(SmallFloatRef.UE5M3, mode, isSat, (f, d) =>
                    (CudaCalls.__nv_cvt_float_to_ue5m3(f, sat, mode), CudaCalls.__nv_cvt_double_to_ue5m3(d, sat, mode)));
            }
        }
    }

    [Fact]
    public void ExhaustiveE8M0AllBFloat16AndMidpoints()
    {
        foreach (var sat in AllSatModes)
        {
            var isSat = sat == __nv_saturation_t.__NV_SATFINITE;
            foreach (var mode in AllRoundModes)
            {
                for (var bits = 0; bits <= ushort.MaxValue; bits++)
                {
                    var bf = new __nv_bfloat16_raw { x = (ushort)bits };
                    var bfExp = SmallFloatRef.EncodeE8M0(SmallFloatRef.FromBFloat16Bits((ushort)bits), mode, isSat);
                    Assert.Equal(bfExp, CudaCalls.__nv_cvt_bfloat16raw_to_e8m0(bf, sat, mode));
                    var f = BitConverter.UInt32BitsToSingle((uint)bits << 16);
                    Assert.Equal(bfExp, CudaCalls.__nv_cvt_float_to_e8m0(f, sat, mode));
                    Assert.Equal(bfExp, CudaCalls.__nv_cvt_double_to_e8m0(f, sat, mode));
                }

                for (var k = -130; k <= 130; k++)
                {
                    var mid = 1.5 * BitConverter.UInt64BitsToDouble((ulong)(k + 1023) << 52);
                    foreach (var d in (double[])[mid, Math.BitDecrement(mid), Math.BitIncrement(mid), -mid, -Math.BitDecrement(mid), -Math.BitIncrement(mid)])
                    {
                        Assert.Equal(SmallFloatRef.EncodeE8M0(SmallFloatRef.FromDouble(d), mode, isSat), CudaCalls.__nv_cvt_double_to_e8m0(d, sat, mode));
                        var f = (float)d;
                        Assert.Equal(SmallFloatRef.EncodeE8M0(SmallFloatRef.FromDouble(f), mode, isSat), CudaCalls.__nv_cvt_float_to_e8m0(f, sat, mode));
                    }

                    var midF = (float)mid;
                    foreach (var f in (float[])[midF, MathF.BitDecrement(midF), MathF.BitIncrement(midF), -midF, -MathF.BitDecrement(midF), -MathF.BitIncrement(midF)])
                    {
                        Assert.Equal(SmallFloatRef.EncodeE8M0(SmallFloatRef.FromDouble(f), mode, isSat), CudaCalls.__nv_cvt_float_to_e8m0(f, sat, mode));
                    }
                }
            }
        }
    }

    [Fact]
    public void ExhaustiveFp6E2M3AllHalfBFloat16AndMidpoints()
    {
        VerifyFp6Format(SmallFloatRef.E2M3, __nv_fp6_interpretation_t.__NV_E2M3);
    }

    [Fact]
    public void ExhaustiveFp6E3M2AllHalfBFloat16AndMidpoints()
    {
        VerifyFp6Format(SmallFloatRef.E3M2, __nv_fp6_interpretation_t.__NV_E3M2);
    }

    [Fact]
    public void ExhaustiveFp4E2M1AllHalfBFloat16AndMidpoints()
    {
        foreach (var mode in AllRoundModes)
        {
            for (var bits = 0; bits <= ushort.MaxValue; bits++)
            {
                var h = new __half_raw { x = (ushort)bits };
                var hExp = SmallFloatRef.Encode(SmallFloatRef.E2M1, SmallFloatRef.FromHalfBits((ushort)bits), mode, true);
                Assert.Equal(hExp, CudaCalls.__nv_cvt_halfraw_to_fp4(h, __nv_fp4_interpretation_t.__NV_E2M1, mode));
                var hf = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
                Assert.Equal(hExp, CudaCalls.__nv_cvt_float_to_fp4(hf, __nv_fp4_interpretation_t.__NV_E2M1, mode));
                Assert.Equal(hExp, CudaCalls.__nv_cvt_double_to_fp4(hf, __nv_fp4_interpretation_t.__NV_E2M1, mode));

                var bf = new __nv_bfloat16_raw { x = (ushort)bits };
                var bfExp = SmallFloatRef.Encode(SmallFloatRef.E2M1, SmallFloatRef.FromBFloat16Bits((ushort)bits), mode, true);
                Assert.Equal(bfExp, CudaCalls.__nv_cvt_bfloat16raw_to_fp4(bf, __nv_fp4_interpretation_t.__NV_E2M1, mode));
            }

            VerifyMidpoints(SmallFloatRef.E2M1, mode, true, (f, d) =>
                (CudaCalls.__nv_cvt_float_to_fp4(f, __nv_fp4_interpretation_t.__NV_E2M1, mode), CudaCalls.__nv_cvt_double_to_fp4(d, __nv_fp4_interpretation_t.__NV_E2M1, mode)));
        }
    }

    [Fact]
    public void AllScalarAndPairBackConversionsMatchReference()
    {
        for (var code = 0; code <= byte.MaxValue; code++)
        {
            var b = (byte)code;
            AssertBackPair(SmallFloatRef.Decode(SmallFloatRef.E4M3, b), CudaCalls.__nv_cvt_fp8_to_halfraw(b, __nv_fp8_interpretation_t.__NV_E4M3), CudaCalls.__nv_cvt_fp8_to_bf16raw(b, __nv_fp8_interpretation_t.__NV_E4M3));
            AssertBackPair(SmallFloatRef.Decode(SmallFloatRef.E5M2, b), CudaCalls.__nv_cvt_fp8_to_halfraw(b, __nv_fp8_interpretation_t.__NV_E5M2), CudaCalls.__nv_cvt_fp8_to_bf16raw(b, __nv_fp8_interpretation_t.__NV_E5M2));
            AssertBackPair(SmallFloatRef.Decode(SmallFloatRef.UE5M3, b), CudaCalls.__nv_cvt_ue5m3_to_halfraw(b), CudaCalls.__nv_cvt_ue5m3_to_bf16raw(b));
            AssertBackBf16(SmallFloatRef.DecodeE8M0(b), CudaCalls.__nv_cvt_e8m0_to_bf16raw(b));
            AssertBackPair(SmallFloatRef.Decode(SmallFloatRef.E2M3, b), CudaCalls.__nv_cvt_fp6_to_halfraw(b, __nv_fp6_interpretation_t.__NV_E2M3), CudaCalls.__nv_cvt_fp6_to_bf16raw(b, __nv_fp6_interpretation_t.__NV_E2M3));
            AssertBackPair(SmallFloatRef.Decode(SmallFloatRef.E3M2, b), CudaCalls.__nv_cvt_fp6_to_halfraw(b, __nv_fp6_interpretation_t.__NV_E3M2), CudaCalls.__nv_cvt_fp6_to_bf16raw(b, __nv_fp6_interpretation_t.__NV_E3M2));
            AssertBackPair(SmallFloatRef.Decode(SmallFloatRef.E2M1, b), CudaCalls.__nv_cvt_fp4_to_halfraw(b, __nv_fp4_interpretation_t.__NV_E2M1), CudaCalls.__nv_cvt_fp4_to_bf16raw(b, __nv_fp4_interpretation_t.__NV_E2M1));
        }

        // All 65,536 pairs for FP8, UE5M3, E8M0, FP6 (including dirty top bits in FP6) and all 256 pairs for FP4.
        for (var packed = 0; packed <= ushort.MaxValue; packed++)
        {
            var u = (ushort)packed;
            var lo = (byte)u;
            var hi = (byte)(u >> 8);
            AssertBackX2(SmallFloatRef.Decode(SmallFloatRef.E4M3, lo), SmallFloatRef.Decode(SmallFloatRef.E4M3, hi), CudaCalls.__nv_cvt_fp8x2_to_halfraw2(u, __nv_fp8_interpretation_t.__NV_E4M3), CudaCalls.__nv_cvt_fp8x2_to_bf162raw(u, __nv_fp8_interpretation_t.__NV_E4M3));
            AssertBackX2(SmallFloatRef.Decode(SmallFloatRef.E5M2, lo), SmallFloatRef.Decode(SmallFloatRef.E5M2, hi), CudaCalls.__nv_cvt_fp8x2_to_halfraw2(u, __nv_fp8_interpretation_t.__NV_E5M2), CudaCalls.__nv_cvt_fp8x2_to_bf162raw(u, __nv_fp8_interpretation_t.__NV_E5M2));
            AssertBackX2(SmallFloatRef.Decode(SmallFloatRef.UE5M3, lo), SmallFloatRef.Decode(SmallFloatRef.UE5M3, hi), CudaCalls.__nv_cvt_ue5m3x2_to_halfraw2(u), CudaCalls.__nv_cvt_ue5m3x2_to_bf162raw(u));
            var e8Bf2 = CudaCalls.__nv_cvt_e8m0x2_to_bf162raw(u);
            AssertBackBf16(SmallFloatRef.DecodeE8M0(lo), new __nv_bfloat16_raw { x = e8Bf2.x });
            AssertBackBf16(SmallFloatRef.DecodeE8M0(hi), new __nv_bfloat16_raw { x = e8Bf2.y });
            AssertBackX2(SmallFloatRef.Decode(SmallFloatRef.E2M3, lo), SmallFloatRef.Decode(SmallFloatRef.E2M3, hi), CudaCalls.__nv_cvt_fp6x2_to_halfraw2(u, __nv_fp6_interpretation_t.__NV_E2M3), CudaCalls.__nv_cvt_fp6x2_to_bf162raw(u, __nv_fp6_interpretation_t.__NV_E2M3));
            AssertBackX2(SmallFloatRef.Decode(SmallFloatRef.E3M2, lo), SmallFloatRef.Decode(SmallFloatRef.E3M2, hi), CudaCalls.__nv_cvt_fp6x2_to_halfraw2(u, __nv_fp6_interpretation_t.__NV_E3M2), CudaCalls.__nv_cvt_fp6x2_to_bf162raw(u, __nv_fp6_interpretation_t.__NV_E3M2));
        }

        for (var packed = 0; packed <= byte.MaxValue; packed++)
        {
            var b = (byte)packed;
            AssertBackX2(
                SmallFloatRef.Decode(SmallFloatRef.E2M1, (byte)(b & 0x0F)),
                SmallFloatRef.Decode(SmallFloatRef.E2M1, (byte)(b >> 4)),
                CudaCalls.__nv_cvt_fp4x2_to_halfraw2(b, __nv_fp4_interpretation_t.__NV_E2M1),
                CudaCalls.__nv_cvt_fp4x2_to_bf162raw(b, __nv_fp4_interpretation_t.__NV_E2M1));
        }
    }

    [Fact]
    public void PairForwardConversionsPackXInLowBitsAndYInHighBits()
    {
        var f2 = new float2 { x = 1.0625f, y = -2f };
        var d2 = new double2 { x = BitConverter.Int64BitsToDouble(0x3FF1000000400000), y = 465.0 };
        var h2 = new __half2_raw { x = BitConverter.HalfToUInt16Bits((Half)1f), y = BitConverter.HalfToUInt16Bits((Half)(-2f)) };
        var bf2 = new __nv_bfloat162_raw { x = BFloat16.FromSingle(3f).Bits, y = BFloat16.FromSingle(0.5f).Bits };

        Assert.Equal((ushort)0xC038, CudaCalls.__nv_cvt_float2_to_fp8x2(f2, __nv_saturation_t.__NV_SATFINITE, __nv_fp8_interpretation_t.__NV_E4M3));
        Assert.Equal((ushort)0x7F39, CudaCalls.__nv_cvt_double2_to_fp8x2(d2, __nv_saturation_t.__NV_NOSAT, __nv_fp8_interpretation_t.__NV_E4M3));
        Assert.Equal((ushort)0xC038, CudaCalls.__nv_cvt_halfraw2_to_fp8x2(h2, __nv_saturation_t.__NV_SATFINITE, __nv_fp8_interpretation_t.__NV_E4M3));
        Assert.Equal((ushort)0x3044, CudaCalls.__nv_cvt_bfloat16raw2_to_fp8x2(bf2, __nv_saturation_t.__NV_SATFINITE, __nv_fp8_interpretation_t.__NV_E4M3));

        Assert.Equal((ushort)0x8079, CudaCalls.__nv_cvt_float2_to_ue5m3x2(f2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((ushort)0xBE78, CudaCalls.__nv_cvt_double2_to_ue5m3x2(d2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundZero));
        Assert.Equal((ushort)0x8078, CudaCalls.__nv_cvt_half2raw_to_ue5m3x2(h2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((ushort)0x7084, CudaCalls.__nv_cvt_bfloat162raw_to_ue5m3x2(bf2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundNearest));

        Assert.Equal((ushort)0x807F, CudaCalls.__nv_cvt_float2_to_e8m0x2(f2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((ushort)0x887F, CudaCalls.__nv_cvt_double2_to_e8m0x2(d2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((ushort)0x7E81, CudaCalls.__nv_cvt_bfloat162raw_to_e8m0x2(bf2, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundPosInf));

        Assert.Equal((ushort)0x3009, CudaCalls.__nv_cvt_float2_to_fp6x2(f2, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((ushort)0x1F09, CudaCalls.__nv_cvt_double2_to_fp6x2(d2, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((ushort)0x3008, CudaCalls.__nv_cvt_halfraw2_to_fp6x2(h2, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((ushort)0x0414, CudaCalls.__nv_cvt_bfloat16raw2_to_fp6x2(bf2, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundNearest));

        Assert.Equal((byte)0xC3, CudaCalls.__nv_cvt_float2_to_fp4x2(f2, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundPosInf));
        Assert.Equal((byte)0x72, CudaCalls.__nv_cvt_double2_to_fp4x2(d2, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0xC2, CudaCalls.__nv_cvt_halfraw2_to_fp4x2(h2, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));
        Assert.Equal((byte)0x15, CudaCalls.__nv_cvt_bfloat16raw2_to_fp4x2(bf2, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundNearest));
    }

    private static void VerifyFp8Format(SmallFloatRef.Spec spec, __nv_fp8_interpretation_t interp)
    {
        foreach (var sat in AllSatModes)
        {
            var isSat = sat == __nv_saturation_t.__NV_SATFINITE;
            for (var bits = 0; bits <= ushort.MaxValue; bits++)
            {
                var h = new __half_raw { x = (ushort)bits };
                var hExp = SmallFloatRef.Encode(spec, SmallFloatRef.FromHalfBits((ushort)bits), cudaRoundMode.cudaRoundNearest, isSat);
                Assert.Equal(hExp, CudaCalls.__nv_cvt_halfraw_to_fp8(h, sat, interp));
                var hf = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
                Assert.Equal(hExp, CudaCalls.__nv_cvt_float_to_fp8(hf, sat, interp));
                Assert.Equal(hExp, CudaCalls.__nv_cvt_double_to_fp8(hf, sat, interp));

                var bf = new __nv_bfloat16_raw { x = (ushort)bits };
                var bfExp = SmallFloatRef.Encode(spec, SmallFloatRef.FromBFloat16Bits((ushort)bits), cudaRoundMode.cudaRoundNearest, isSat);
                Assert.Equal(bfExp, CudaCalls.__nv_cvt_bfloat16raw_to_fp8(bf, sat, interp));
            }

            VerifyMidpoints(spec, cudaRoundMode.cudaRoundNearest, isSat, (f, d) =>
                (CudaCalls.__nv_cvt_float_to_fp8(f, sat, interp), CudaCalls.__nv_cvt_double_to_fp8(d, sat, interp)));
        }
    }

    private static void VerifyFp6Format(SmallFloatRef.Spec spec, __nv_fp6_interpretation_t interp)
    {
        foreach (var mode in AllRoundModes)
        {
            for (var bits = 0; bits <= ushort.MaxValue; bits++)
            {
                var h = new __half_raw { x = (ushort)bits };
                var hExp = SmallFloatRef.Encode(spec, SmallFloatRef.FromHalfBits((ushort)bits), mode, true);
                Assert.Equal(hExp, CudaCalls.__nv_cvt_halfraw_to_fp6(h, interp, mode));
                var hf = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
                Assert.Equal(hExp, CudaCalls.__nv_cvt_float_to_fp6(hf, interp, mode));
                Assert.Equal(hExp, CudaCalls.__nv_cvt_double_to_fp6(hf, interp, mode));

                var bf = new __nv_bfloat16_raw { x = (ushort)bits };
                var bfExp = SmallFloatRef.Encode(spec, SmallFloatRef.FromBFloat16Bits((ushort)bits), mode, true);
                Assert.Equal(bfExp, CudaCalls.__nv_cvt_bfloat16raw_to_fp6(bf, interp, mode));
            }

            VerifyMidpoints(spec, mode, true, (f, d) =>
                (CudaCalls.__nv_cvt_float_to_fp6(f, interp, mode), CudaCalls.__nv_cvt_double_to_fp6(d, interp, mode)));
        }
    }

    private static void VerifyMidpoints(SmallFloatRef.Spec spec, cudaRoundMode mode, bool sat, Func<float, double, (byte F, byte D)> convert)
    {
        var values = new List<double>();
        for (var code = 0; code <= spec.MaxCode; code++)
        {
            var num = SmallFloatRef.Decode(spec, (byte)code);
            if (!num.IsNaN && !num.IsInf)
            {
                values.Add(SmallFloatRef.ToDoubleExact(num));
            }
        }

        values.Sort();
        var probes = new List<double>();
        for (var i = 0; i + 1 < values.Count; i++)
        {
            var mid = 0.5 * (values[i] + values[i + 1]);
            probes.Add(mid);
            probes.Add(-mid);
        }

        // Also include the first overflow midpoint just past MaxCode.
        var max = values[^1];
        var prev = values[^2];
        var overMid = max + (0.5 * (max - prev));
        probes.Add(overMid);
        probes.Add(-overMid);

        foreach (ref readonly var mid in CollectionsMarshal.AsSpan(probes))
        {
            foreach (var d in (double[])[mid, Math.BitDecrement(mid), Math.BitIncrement(mid)])
            {
                var dExp = SmallFloatRef.Encode(spec, SmallFloatRef.FromDouble(d), mode, sat);
                Assert.Equal(dExp, convert(0f, d).D);
            }

            var fMid = (float)mid;
            foreach (var f in (float[])[fMid, MathF.BitDecrement(fMid), MathF.BitIncrement(fMid)])
            {
                var fExp = SmallFloatRef.Encode(spec, SmallFloatRef.FromDouble(f), mode, sat);
                Assert.Equal(fExp, convert(f, 0.0).F);
            }
        }
    }

    private static void AssertBackPair(SmallFloatRef.ExactNum expected, __half_raw h, __nv_bfloat16_raw bf)
    {
        AssertBackHalf(expected, h);
        AssertBackBf16(expected, bf);
    }

    private static void AssertBackX2(SmallFloatRef.ExactNum lo, SmallFloatRef.ExactNum hi, __half2_raw h2, __nv_bfloat162_raw bf2)
    {
        AssertBackHalf(lo, new __half_raw { x = h2.x });
        AssertBackHalf(hi, new __half_raw { x = h2.y });
        AssertBackBf16(lo, new __nv_bfloat16_raw { x = bf2.x });
        AssertBackBf16(hi, new __nv_bfloat16_raw { x = bf2.y });
    }

    private static void AssertBackHalf(SmallFloatRef.ExactNum expected, __half_raw actual)
    {
        if (expected.IsNaN)
        {
            Assert.True(Half.IsNaN(BitConverter.UInt16BitsToHalf(actual.x)));
            return;
        }

        Assert.Equal(SmallFloatRef.ToHalfBitsNearestEven(expected), actual.x);
    }

    private static void AssertBackBf16(SmallFloatRef.ExactNum expected, __nv_bfloat16_raw actual)
    {
        if (expected.IsNaN)
        {
            Assert.True(float.IsNaN(BitConverter.UInt32BitsToSingle((uint)actual.x << 16)));
            return;
        }

        Assert.Equal(SmallFloatRef.ToBFloat16BitsNearestEven(expected), actual.x);
    }
}
