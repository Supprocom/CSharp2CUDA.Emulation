using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact single-rounding encoders and decoders for CUDA's 8-, 6- and 4-bit floating-point formats.</summary>
internal static class SmallFloatEncoding
{
    internal readonly record struct Format(
        int FractionBits,
        int Bias,
        bool IsSigned,
        byte ReadMask,
        byte SignMask,
        byte MaxCode,
        int InfCode,
        byte NanCode,
        bool HasNan)
    {
        internal int MinNormalExp => 1 - Bias;
    }

    internal static readonly Format E4M3 = new(
        FractionBits: 3, Bias: 7, IsSigned: true, ReadMask: 0xFF, SignMask: 0x80, MaxCode: 0x7E, InfCode: -1, NanCode: 0x7F, HasNan: true);

    internal static readonly Format E5M2 = new(
        FractionBits: 2, Bias: 15, IsSigned: true, ReadMask: 0xFF, SignMask: 0x80, MaxCode: 0x7B, InfCode: 0x7C, NanCode: 0x7F, HasNan: true);

    internal static readonly Format UE5M3 = new(
        FractionBits: 3, Bias: 15, IsSigned: false, ReadMask: 0xFF, SignMask: 0x00, MaxCode: 0xFE, InfCode: -1, NanCode: 0xFF, HasNan: true);

    internal static readonly Format E2M3 = new(
        FractionBits: 3, Bias: 1, IsSigned: true, ReadMask: 0x3F, SignMask: 0x20, MaxCode: 0x1F, InfCode: -1, NanCode: 0x1F, HasNan: false);

    internal static readonly Format E3M2 = new(
        FractionBits: 2, Bias: 3, IsSigned: true, ReadMask: 0x3F, SignMask: 0x20, MaxCode: 0x1F, InfCode: -1, NanCode: 0x1F, HasNan: false);

    internal static readonly Format E2M1 = new(
        FractionBits: 1, Bias: 1, IsSigned: true, ReadMask: 0x0F, SignMask: 0x08, MaxCode: 0x07, InfCode: -1, NanCode: 0x07, HasNan: false);

    private const int E8M0Bias = 127;
    // UGG override: UGG7001
    // Why: these are the fixed exponent bounds of the E8M0 scale format (bias 127, codes 0x00..0xFE); with other values, encoding no longer matches OCP MX v1.0.
    private const int
        E8M0MinExp = -127,
        E8M0MaxExp = 127;
    private const byte E8M0MaxCode = 0xFE;
    private const byte E8M0NanCode = 0xFF;
    private const int DoubleExponentBias = 1023;
    private const int DoubleFractionBits = 52;
    private const int BFloat16ToFloatShift = 16;

    internal static Format FromFp8(__nv_fp8_interpretation_t interpretation) =>
        interpretation == __nv_fp8_interpretation_t.__NV_E5M2 ? E5M2 : E4M3;

    internal static Format FromFp6(__nv_fp6_interpretation_t interpretation) =>
        interpretation == __nv_fp6_interpretation_t.__NV_E3M2 ? E3M2 : E2M3;

    internal static bool IsSaturate(__nv_saturation_t saturation) =>
        saturation != __nv_saturation_t.__NV_NOSAT;

    internal static double HalfRawToDouble(__half_raw raw) =>
        (double)BitConverter.UInt16BitsToHalf(raw.x);

    internal static double BFloat16RawToDouble(__nv_bfloat16_raw raw) =>
        BitConverter.UInt32BitsToSingle((uint)raw.x << BFloat16ToFloatShift);

    internal static byte EncodeDouble(Format format, double value, bool saturate, cudaRoundMode mode)
    {
        if (double.IsNaN(value))
        {
            return format.NanCode;
        }

        var negative = double.IsNegative(value);
        if (double.IsInfinity(value))
        {
            return EncodeOverflow(format, negative, saturate);
        }

        var (isNeg, significand, exponent) = ExactRounding.Split(value);
        return EncodeFinite(format, isNeg, significand, exponent, saturate, mode);
    }

    internal static byte EncodeInt64(Format format, long value, bool saturate, cudaRoundMode mode)
    {
        var negative = value < 0;
        var magnitude = negative ? 0UL - (ulong)value : (ulong)value;
        return EncodeFinite(format, negative, magnitude, 0, saturate, mode);
    }

    internal static byte EncodeUInt64(Format format, ulong value, bool saturate, cudaRoundMode mode) =>
        EncodeFinite(format, negative: false, value, 0, saturate, mode);

    internal static byte EncodeDoubleToE8M0(double value, bool saturate, cudaRoundMode mode)
    {
        if (double.IsNaN(value))
        {
            return E8M0NanCode;
        }

        if (double.IsInfinity(value))
        {
            return saturate ? E8M0MaxCode : E8M0NanCode;
        }

        var (_, significand, exponent) = ExactRounding.Split(value);
        return EncodeE8M0Finite(significand, exponent, saturate, mode);
    }

    internal static byte EncodeInt64ToE8M0(long value, bool saturate, cudaRoundMode mode)
    {
        var magnitude = value < 0 ? 0UL - (ulong)value : (ulong)value;
        return EncodeE8M0Finite(magnitude, 0, saturate, mode);
    }

    internal static byte EncodeUInt64ToE8M0(ulong value, bool saturate, cudaRoundMode mode) =>
        EncodeE8M0Finite(value, 0, saturate, mode);

    internal static double DecodeToDouble(Format format, byte raw)
    {
        var code = raw & format.ReadMask;
        var negative = format.IsSigned && (code & format.SignMask) != 0;
        var magnitude = format.IsSigned ? code & (format.SignMask - 1) : code;
        if (magnitude > format.MaxCode)
        {
            if (format.InfCode >= 0 && magnitude == format.InfCode)
            {
                return negative ? double.NegativeInfinity : double.PositiveInfinity;
            }

            return double.NaN;
        }

        var expField = magnitude >> format.FractionBits;
        var fracField = magnitude & ((1 << format.FractionBits) - 1);
        double value;
        if (expField == 0)
        {
            value = fracField * Pow2Double(format.MinNormalExp - format.FractionBits);
        }
        else
        {
            value = ((1 << format.FractionBits) + fracField) * Pow2Double(expField - format.Bias - format.FractionBits);
        }

        return negative ? -value : value;
    }

    internal static double DecodeE8M0ToDouble(byte raw) =>
        raw == E8M0NanCode ? double.NaN : Pow2Double(raw - E8M0Bias);

    internal static __half_raw DoubleToHalfRaw(double value) =>
        new() { x = BitConverter.HalfToUInt16Bits((Half)value) };

    internal static __nv_bfloat16_raw DoubleToBFloat16Raw(double value) =>
        new() { x = SmallFloatRounding.DoubleToBFloat16(value).Bits };

    internal static ushort PackPair(byte lo, byte hi) =>
        (ushort)(lo | (hi << 8));

    internal static uint PackQuad(byte x, byte y, byte z, byte w) =>
        x | ((uint)y << 8) | ((uint)z << 16) | ((uint)w << 24);

    internal static byte PackFp4Pair(byte lo, byte hi) =>
        (byte)(lo | (hi << 4));

    internal static ushort PackFp4Quad(byte x, byte y, byte z, byte w) =>
        (ushort)(x | (y << 4) | (z << 8) | (w << 12));

    internal static byte UnpackByte(uint packed, int index) =>
        (byte)(packed >> (index * 8));

    internal static byte UnpackNibble(uint packed, int index) =>
        (byte)((packed >> (index * 4)) & 0x0F);

    private static byte EncodeFinite(Format format, bool negative, ulong significand, int exponent, bool saturate, cudaRoundMode mode)
    {
        var effectiveNeg = format.IsSigned && negative;
        var sign = effectiveNeg ? format.SignMask : (byte)0;
        if (significand == 0UL)
        {
            return sign;
        }

        var bitLength = 64 - BitOperations.LeadingZeroCount(significand);
        var msbExp = exponent + bitLength - 1;
        var k = Math.Max(msbExp, format.MinNormalExp);
        var shift = k - format.FractionBits - exponent;
        var (kept, half, rest) = ShiftSignificand(significand, bitLength, shift);
        var roundUp = mode switch
        {
            cudaRoundMode.cudaRoundZero => false,
            cudaRoundMode.cudaRoundPosInf => !effectiveNeg && (half || rest),
            cudaRoundMode.cudaRoundMinInf => effectiveNeg && (half || rest),
            _ => half && (rest || (kept & 1UL) != 0UL),
        };
        if (roundUp)
        {
            kept++;
        }

        if (kept == 0UL)
        {
            return sign;
        }

        var code = ComputeCode(format, k, kept);
        if (code > format.MaxCode)
        {
            return EncodeOverflow(format, effectiveNeg, saturate);
        }

        return (byte)(sign | (byte)code);
    }

    private static (ulong Kept, bool Half, bool Sticky) ShiftSignificand(ulong significand, int bitLength, int shift)
    {
        if (shift <= 0)
        {
            return (significand << -shift, false, false);
        }

        if (shift > bitLength)
        {
            return (0UL, false, true);
        }

        var halfMask = 1UL << (shift - 1);
        var kept = shift == sizeof(ulong) * 8 ? 0UL : significand >> shift;
        var half = (significand & halfMask) != 0UL;
        var rest = (significand & (halfMask - 1UL)) != 0UL;
        return (kept, half, rest);
    }

    private static int ComputeCode(Format format, int k, ulong kept)
    {
        var hiddenBit = 1UL << format.FractionBits;
        if (k == format.MinNormalExp && kept < hiddenBit)
        {
            return (int)kept;
        }

        if (kept == (hiddenBit << 1))
        {
            kept = hiddenBit;
            k++;
        }

        var expField = k + format.Bias;
        return (expField << format.FractionBits) + (int)(kept - hiddenBit);
    }

    private static byte EncodeOverflow(Format format, bool negative, bool saturate)
    {
        var sign = format.IsSigned && negative ? format.SignMask : (byte)0;
        if (saturate || !format.HasNan)
        {
            return (byte)(sign | format.MaxCode);
        }

        var overflowCode = format.InfCode >= 0 ? (byte)format.InfCode : format.NanCode;
        return (byte)(sign | overflowCode);
    }

    private static byte EncodeE8M0Finite(ulong significand, int exponent, bool saturate, cudaRoundMode mode)
    {
        if (significand == 0UL)
        {
            return 0x00;
        }

        var bitLength = 64 - BitOperations.LeadingZeroCount(significand);
        var k = exponent + bitLength - 1;
        if (!BitOperations.IsPow2(significand))
        {
            var roundUp = mode switch
            {
                cudaRoundMode.cudaRoundZero => false,
                cudaRoundMode.cudaRoundMinInf => false,
                cudaRoundMode.cudaRoundNearest => ((significand >> (bitLength - 2)) & 1UL) != 0UL,
                _ => true,
            };
            if (roundUp)
            {
                k++;
            }
        }

        if (k < E8M0MinExp)
        {
            k = E8M0MinExp;
        }

        if (k > E8M0MaxExp)
        {
            return saturate ? E8M0MaxCode : E8M0NanCode;
        }

        return (byte)(k + E8M0Bias);
    }

    private static double Pow2Double(int exponent) =>
        BitConverter.UInt64BitsToDouble((ulong)(exponent + DoubleExponentBias) << DoubleFractionBits);
}
