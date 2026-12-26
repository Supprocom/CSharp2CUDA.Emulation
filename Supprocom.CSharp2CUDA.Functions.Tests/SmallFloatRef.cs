using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

internal static class SmallFloatRef
{
    internal readonly record struct Spec(
        string Name,
        int ExpBits,
        int FracBits,
        int Bias,
        bool Signed,
        byte ReadMask,
        byte MaxCode,
        int InfCode,
        int NanCode)
    {
        internal byte SignMask => Signed ? (byte)(1 << (ExpBits + FracBits)) : (byte)0;
    }

    internal static readonly Spec E4M3 = new("e4m3", 4, 3, 7, true, 0xFF, 0x7E, -1, 0x7F);
    internal static readonly Spec E5M2 = new("e5m2", 5, 2, 15, true, 0xFF, 0x7B, 0x7C, 0x7F);
    internal static readonly Spec UE5M3 = new("ue5m3", 5, 3, 15, false, 0xFF, 0xFE, -1, 0xFF);
    internal static readonly Spec E2M3 = new("e2m3", 2, 3, 1, true, 0x3F, 0x1F, -1, -1);
    internal static readonly Spec E3M2 = new("e3m2", 3, 2, 3, true, 0x3F, 0x1F, -1, -1);
    internal static readonly Spec E2M1 = new("e2m1", 2, 1, 1, true, 0x0F, 0x07, -1, -1);

    internal readonly record struct ExactNum(bool IsNaN, bool IsInf, bool Negative, BigInteger Numerator, int Exp2)
    {
        internal static ExactNum NaN => new(true, false, false, BigInteger.Zero, 0);

        internal static ExactNum Inf(bool negative) => new(false, true, negative, BigInteger.Zero, 0);

        internal static ExactNum Zero(bool negative) => new(false, false, negative, BigInteger.Zero, 0);

        internal static ExactNum FromRational(bool negative, BigInteger num, int exp2)
        {
            if (num.IsZero)
            {
                return Zero(negative);
            }

            return new ExactNum(false, false, negative, num, exp2);
        }

        internal int FloorLog2Abs() => (int)Numerator.GetBitLength() - 1 + Exp2;
    }

    internal static ExactNum FromDouble(double value)
    {
        if (double.IsNaN(value))
        {
            return ExactNum.NaN;
        }

        var negative = double.IsNegative(value);
        if (double.IsInfinity(value))
        {
            return ExactNum.Inf(negative);
        }

        var bits = BitConverter.DoubleToUInt64Bits(value);
        var expField = (int)((bits >> 52) & 0x7FFUL);
        var frac = bits & ((1UL << 52) - 1UL);
        if (expField == 0)
        {
            return ExactNum.FromRational(negative, frac, -1074);
        }

        return ExactNum.FromRational(negative, frac | (1UL << 52), expField - 1075);
    }

    internal static ExactNum FromHalfBits(ushort bits)
    {
        var negative = (bits & 0x8000) != 0;
        var expField = (bits >> 10) & 0x1F;
        var frac = bits & 0x3FF;
        if (expField == 0x1F)
        {
            return frac == 0 ? ExactNum.Inf(negative) : ExactNum.NaN;
        }

        if (expField == 0)
        {
            return ExactNum.FromRational(negative, frac, -24);
        }

        return ExactNum.FromRational(negative, frac | 0x400, expField - 25);
    }

    internal static ExactNum FromBFloat16Bits(ushort bits)
    {
        var negative = (bits & 0x8000) != 0;
        var expField = (bits >> 7) & 0xFF;
        var frac = bits & 0x7F;
        if (expField == 0xFF)
        {
            return frac == 0 ? ExactNum.Inf(negative) : ExactNum.NaN;
        }

        if (expField == 0)
        {
            return ExactNum.FromRational(negative, frac, -133);
        }

        return ExactNum.FromRational(negative, frac | 0x80, expField - 134);
    }

    internal static ExactNum Decode(Spec spec, byte raw)
    {
        var code = raw & spec.ReadMask;
        var negative = spec.Signed && (code & spec.SignMask) != 0;
        var mag = spec.Signed ? code & (spec.SignMask - 1) : code;
        if (mag > spec.MaxCode)
        {
            return spec.InfCode >= 0 && mag == spec.InfCode ? ExactNum.Inf(negative) : ExactNum.NaN;
        }

        var ef = mag >> spec.FracBits;
        var fr = mag & ((1 << spec.FracBits) - 1);
        if (ef == 0)
        {
            return ExactNum.FromRational(negative, fr, 1 - spec.Bias - spec.FracBits);
        }

        return ExactNum.FromRational(negative, (1 << spec.FracBits) + fr, ef - spec.Bias - spec.FracBits);
    }

    internal static ExactNum DecodeE8M0(byte raw) =>
        raw == 0xFF ? ExactNum.NaN : ExactNum.FromRational(false, BigInteger.One, raw - 127);

    internal static byte Encode(Spec spec, ExactNum x, cudaRoundMode mode, bool sat)
    {
        if (x.IsNaN)
        {
            return spec.NanCode < 0 ? spec.MaxCode : (byte)spec.NanCode;
        }

        var neg = spec.Signed && x.Negative;
        var sign = neg ? spec.SignMask : (byte)0;
        if (x.IsInf)
        {
            return OverflowCode(spec, sign, sat);
        }

        if (x.Numerator.IsZero)
        {
            return sign;
        }

        var emin = 1 - spec.Bias;
        var k = Math.Max(x.FloorLog2Abs(), emin);
        var stepExp = k - spec.FracBits;
        var n = RoundScaled(x.Numerator, x.Exp2 - stepExp, mode, neg);
        if (n.IsZero)
        {
            return sign;
        }

        var code = ValueToUnlimitedCode(spec, emin, k, n);
        return code > spec.MaxCode ? OverflowCode(spec, sign, sat) : (byte)(sign | (byte)code);
    }

    internal static byte EncodeE8M0(ExactNum x, cudaRoundMode mode, bool sat)
    {
        if (x.IsNaN)
        {
            return 0xFF;
        }

        if (x.IsInf)
        {
            return sat ? (byte)0xFE : (byte)0xFF;
        }

        if (x.Numerator.IsZero)
        {
            return 0x00;
        }

        var k = x.FloorLog2Abs();
        var num = x.Numerator;
        var isPow2 = (num & (num - 1)).IsZero;
        if (!isPow2)
        {
            var effectiveMode = mode is cudaRoundMode.cudaRoundNearest or cudaRoundMode.cudaRoundZero or cudaRoundMode.cudaRoundMinInf or cudaRoundMode.cudaRoundPosInf
                ? mode
                : cudaRoundMode.cudaRoundPosInf;
            if (effectiveMode == cudaRoundMode.cudaRoundPosInf)
            {
                k++;
            }
            else if (effectiveMode == cudaRoundMode.cudaRoundNearest)
            {
                // Exact check: |x| >= 1.5 * 2^k <=> num * 2^(exp2 - k + 1) >= 3 * 2^0.
                var shift = x.Exp2 - k + 1;
                var lhs = shift >= 0 ? num << shift : num;
                var rhs = shift >= 0 ? new BigInteger(3) : new BigInteger(3) << -shift;
                if (lhs >= rhs)
                {
                    k++;
                }
            }
        }

        if (k < -127)
        {
            k = -127;
        }

        return k > 127 ? (sat ? (byte)0xFE : (byte)0xFF) : (byte)(k + 127);
    }

    internal static double ToDoubleExact(ExactNum x)
    {
        if (x.IsNaN)
        {
            return double.NaN;
        }

        if (x.IsInf)
        {
            return x.Negative ? double.NegativeInfinity : double.PositiveInfinity;
        }

        if (x.Numerator.IsZero)
        {
            return x.Negative ? -0.0 : 0.0;
        }

        var mag = (double)x.Numerator * BitConverter.UInt64BitsToDouble((ulong)(x.Exp2 + 1023) << 52);
        return x.Negative ? -mag : mag;
    }

    internal static ushort ToHalfBitsNearestEven(ExactNum x)
    {
        if (x.IsNaN)
        {
            return 0x7E00;
        }

        var sign = x.Negative ? (ushort)0x8000 : (ushort)0;
        if (x.IsInf)
        {
            return (ushort)(sign | 0x7C00);
        }

        if (x.Numerator.IsZero)
        {
            return sign;
        }

        var k = Math.Max(x.FloorLog2Abs(), -14);
        var n = RoundScaled(x.Numerator, x.Exp2 - (k - 10), cudaRoundMode.cudaRoundNearest, x.Negative);
        if (n.IsZero)
        {
            return sign;
        }

        var nBits = (int)n.GetBitLength();
        if (nBits == 12)
        {
            n >>= 1;
            k++;
        }

        if (k > 15)
        {
            return (ushort)(sign | 0x7C00);
        }

        var bits = nBits <= 10 && k == -14 ? (int)n : ((k + 15) << 10) + (int)(n - 1024);
        return (ushort)(sign | (ushort)bits);
    }

    internal static ushort ToBFloat16BitsNearestEven(ExactNum x)
    {
        if (x.IsNaN)
        {
            return 0x7FC0;
        }

        var sign = x.Negative ? (ushort)0x8000 : (ushort)0;
        if (x.IsInf)
        {
            return (ushort)(sign | 0x7F80);
        }

        if (x.Numerator.IsZero)
        {
            return sign;
        }

        var k = Math.Max(x.FloorLog2Abs(), -126);
        var n = RoundScaled(x.Numerator, x.Exp2 - (k - 7), cudaRoundMode.cudaRoundNearest, x.Negative);
        if (n.IsZero)
        {
            return sign;
        }

        var nBits = (int)n.GetBitLength();
        if (nBits == 9)
        {
            n >>= 1;
            k++;
        }

        if (k > 127)
        {
            return (ushort)(sign | 0x7F80);
        }

        var bits = nBits <= 7 && k == -126 ? (int)n : ((k + 127) << 7) + (int)(n - 128);
        return (ushort)(sign | (ushort)bits);
    }

    internal static BigInteger TruncateTowardZero(ExactNum x)
    {
        if (x.Numerator.IsZero || x.Exp2 >= 0)
        {
            var mag = x.Exp2 >= 0 ? x.Numerator << x.Exp2 : BigInteger.Zero;
            return x.Negative ? -mag : mag;
        }

        var abs = x.Numerator >> -x.Exp2;
        return x.Negative ? -abs : abs;
    }

    private static BigInteger RoundScaled(BigInteger num, int shift, cudaRoundMode mode, bool neg)
    {
        if (shift >= 0)
        {
            return num << shift;
        }

        var rShift = -shift;
        var q = num >> rShift;
        var rem = num & ((BigInteger.One << rShift) - 1);
        if (rem.IsZero)
        {
            return q;
        }

        var half = BigInteger.One << (rShift - 1);
        var roundUp = mode switch
        {
            cudaRoundMode.cudaRoundZero => false,
            cudaRoundMode.cudaRoundPosInf => !neg,
            cudaRoundMode.cudaRoundMinInf => neg,
            _ => rem > half || (rem == half && !q.IsEven),
        };
        return roundUp ? q + 1 : q;
    }

    private static int ValueToUnlimitedCode(Spec spec, int emin, int k, BigInteger n)
    {
        var hidden = BigInteger.One << spec.FracBits;
        if (k == emin && n < hidden)
        {
            return (int)n;
        }

        if (n == (hidden << 1))
        {
            n = hidden;
            k++;
        }

        return ((k + spec.Bias) << spec.FracBits) + (int)(n - hidden);
    }

    private static byte OverflowCode(Spec spec, byte sign, bool sat)
    {
        if (sat || spec.NanCode < 0)
        {
            return (byte)(sign | spec.MaxCode);
        }

        return (byte)(sign | (spec.InfCode >= 0 ? (byte)spec.InfCode : (byte)spec.NanCode));
    }
}
