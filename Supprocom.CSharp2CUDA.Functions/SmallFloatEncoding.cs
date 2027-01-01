using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>The encoders, packing and E8M0 codes of CUDA's 8-, 6- and 4-bit floating-point formats.</summary>
internal static class SmallFloatEncoding
{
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

    internal static BinaryFormat FromFp8(__nv_fp8_interpretation_t interpretation) =>
        interpretation == __nv_fp8_interpretation_t.__NV_E5M2 ? BinaryFormat.E5M2 : BinaryFormat.E4M3;

    internal static BinaryFormat FromFp6(__nv_fp6_interpretation_t interpretation) =>
        interpretation == __nv_fp6_interpretation_t.__NV_E3M2 ? BinaryFormat.E3M2 : BinaryFormat.E2M3;

    internal static bool IsSaturate(__nv_saturation_t saturation) =>
        saturation != __nv_saturation_t.__NV_NOSAT;

    internal static double HalfRawToDouble(__half_raw raw) =>
        (double)BitConverter.UInt16BitsToHalf(raw.x);

    internal static double BFloat16RawToDouble(__nv_bfloat16_raw raw) =>
        BitConverter.UInt32BitsToSingle((uint)raw.x << BFloat16ToFloatShift);

    internal static ExactRounding.Mode ToMode(cudaRoundMode mode) =>
        mode switch
        {
            cudaRoundMode.cudaRoundZero => ExactRounding.Mode.TowardZero,
            cudaRoundMode.cudaRoundPosInf => ExactRounding.Mode.Up,
            cudaRoundMode.cudaRoundMinInf => ExactRounding.Mode.Down,
            _ => ExactRounding.Mode.NearestEven,
        };

    internal static byte EncodeDouble(in BinaryFormat format, double value, bool saturate, cudaRoundMode mode) =>
        (byte)format.Encode(value, ToMode(mode), saturate);

    internal static byte EncodeInt64(in BinaryFormat format, long value, bool saturate, cudaRoundMode mode) =>
        (byte)format.Encode(value, ToMode(mode), saturate);

    internal static byte EncodeUInt64(in BinaryFormat format, ulong value, bool saturate, cudaRoundMode mode) =>
        (byte)format.Encode(value, ToMode(mode), saturate);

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

    internal static double DecodeE8M0ToDouble(byte raw) =>
        raw == E8M0NanCode ? double.NaN : Pow2Double(raw - E8M0Bias);

    internal static __half_raw DoubleToHalfRaw(double value) =>
        new() { x = BitConverter.HalfToUInt16Bits((Half)value) };

    internal static __nv_bfloat16_raw DoubleToBFloat16Raw(double value) =>
        new() { x = SmallFloatConversion.DoubleToBFloat16(value).Bits };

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
