using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact arbitrary-precision floating-point accumulator using <see cref="BigInteger"/> for single-rounded sums, products, and casts.</summary>
internal struct ExactSum
{
    // UGG override: UGG7001
    // Why: TF32 keeps its 19 bits at the top of a binary32 word, 13 bits up.
    private const int Tf32Shift = 13;

    private BigInteger _sum;
    private int _exponent;
    private bool _hasValue;
    private bool _hasNegZero;
    private bool _hasPosZero;
    private bool _hasPosInf;
    private bool _hasNegInf;
    private bool _hasNan;

    internal void Add(double value)
    {
        if (!TakesSpecial(value, double.IsInfinity(value)))
        {
            var (negative, significand, exponent) = ExactRounding.Split(value);
            AddTerm(negative, significand, exponent);
        }
    }

    internal void AddProduct(double left, double right)
    {
        if (!TakesSpecial(left * right, double.IsInfinity(left) || double.IsInfinity(right)))
        {
            var a = ExactRounding.Split(left);
            var b = ExactRounding.Split(right);
            AddTerm(a.Negative != b.Negative, (BigInteger)((UInt128)a.Significand * b.Significand), a.Exponent + b.Exponent);
        }
    }

    internal void AddScaledProduct(double a, double scaleA, double b, double scaleB)
    {
        var infinite = double.IsInfinity(a) || double.IsInfinity(scaleA) || double.IsInfinity(b) || double.IsInfinity(scaleB);
        if (!TakesSpecial(a * scaleA * b * scaleB, infinite))
        {
            var sa = ExactRounding.Split(a);
            var ssa = ExactRounding.Split(scaleA);
            var sb = ExactRounding.Split(b);
            var ssb = ExactRounding.Split(scaleB);
            AddTerm(
                sa.Negative ^ ssa.Negative ^ sb.Negative ^ ssb.Negative,
                (BigInteger)sa.Significand * ssa.Significand * sb.Significand * ssb.Significand,
                sa.Exponent + ssa.Exponent + sb.Exponent + ssb.Exponent);
        }
    }

    /// <summary>The exact a * b + c * d of finite numbers, as a sign, an integer and its power of two.</summary>
    internal static (bool Negative, BigInteger Magnitude, int Exponent) OfProducts(double a, double b, double c, double d)
    {
        var sum = default(ExactSum);
        sum.AddProduct(a, b);
        sum.AddProduct(c, d);

        // A zero is negative only when both products are -0.
        var negative = sum._hasValue ? sum._sum.Sign < 0 : sum._hasNegZero && !sum._hasPosZero;
        return (negative, BigInteger.Abs(sum._sum), sum._exponent);
    }

    /// <summary>The bits of the sum, rounded once to the format. Saturation clamps a finite overflow, not an infinite term.</summary>
    internal readonly ulong ToBits(in BinaryFormat format, rounding_mode rounding, bool saturate)
    {
        if (_hasNan || (_hasPosInf && _hasNegInf))
        {
            return format.NanBits;
        }

        if (_hasPosInf || _hasNegInf)
        {
            return format.InfinityBits | (_hasNegInf ? format.SignBit : 0UL);
        }

        if (_sum.IsZero)
        {
            // An exact cancellation is -0 only when rounding down; zero terms alone keep -0 only if all are -0.
            var negativeZero = _hasValue ? rounding == rounding_mode.round_toward_negative : _hasNegZero && !_hasPosZero;
            return negativeZero ? format.SignBit : 0UL;
        }

        var mode = rounding switch
        {
            rounding_mode.round_toward_zero => ExactRounding.Mode.TowardZero,
            rounding_mode.round_toward_negative => ExactRounding.Mode.Down,
            rounding_mode.round_toward_positive => ExactRounding.Mode.Up,
            _ => ExactRounding.Mode.NearestEven,
        };

        // ExactRounding takes 128 bits; the bits dropped below them only say whether anything is left.
        var negative = _sum.Sign < 0;
        var magnitude = BigInteger.Abs(_sum);
        var dropped = Math.Max((int)magnitude.GetBitLength() - (Unsafe.SizeOf<UInt128>() * 8), 0);
        var sticky = dropped > 0 && BigInteger.TrailingZeroCount(magnitude) < dropped;
        var bits = ExactRounding.Round(
            format,
            negative,
            (UInt128)(magnitude >> dropped),
            _exponent + dropped,
            sticky,
            mode,
            rounding == rounding_mode.round_ties_to_away);

        // An undefined rounding value saturates on overflow, as it always has.
        if (bits == format.InfinityBits && (saturate || !Enum.IsDefined(rounding)))
        {
            bits--;
        }

        return bits | (negative ? format.SignBit : 0UL);
    }

    internal readonly double ToDouble(rounding_mode mode, bool saturate = false) =>
        BitConverter.UInt64BitsToDouble(ToBits(BinaryFormat.Double, mode, saturate));

    internal readonly float ToSingle(rounding_mode mode, bool saturate = false) =>
        BitConverter.UInt32BitsToSingle((uint)ToBits(BinaryFormat.Single, mode, saturate));

    internal readonly Half ToHalf(rounding_mode mode, bool saturate = false) =>
        BitConverter.UInt16BitsToHalf((ushort)ToBits(BinaryFormat.Half, mode, saturate));

    internal readonly BFloat16 ToBFloat16(rounding_mode mode, bool saturate = false) =>
        new((ushort)ToBits(BinaryFormat.BFloat16, mode, saturate));

    // NaN and infinity reach TF32 through its conversion from float.
    internal readonly Tf32 ToTf32(rounding_mode mode, bool saturate = false) =>
        _hasNan || _hasPosInf || _hasNegInf
            ? new Tf32((float)ToDouble(mode))
            : Unsafe.BitCast<uint, Tf32>((uint)ToBits(BinaryFormat.Tf32, mode, saturate) << Tf32Shift);

    // Records a NaN or infinite term; quick is the term as double arithmetic gives it.
    private bool TakesSpecial(double quick, bool infinite)
    {
        if (double.IsNaN(quick))
        {
            _hasNan = true;
            return true;
        }

        if (!infinite)
        {
            return false;
        }

        if (double.IsPositiveInfinity(quick))
        {
            _hasPosInf = true;
        }
        else
        {
            _hasNegInf = true;
        }

        return true;
    }

    private void AddTerm(bool negative, BigInteger magnitude, int exponent)
    {
        if (magnitude.IsZero)
        {
            if (negative)
            {
                _hasNegZero = true;
            }
            else
            {
                _hasPosZero = true;
            }

            return;
        }

        if (!_hasValue)
        {
            _sum = negative ? -magnitude : magnitude;
            _exponent = exponent;
            _hasValue = true;
            return;
        }

        if (exponent >= _exponent)
        {
            magnitude <<= exponent - _exponent;
        }
        else
        {
            _sum <<= _exponent - exponent;
            _exponent = exponent;
        }

        _sum = negative ? _sum - magnitude : _sum + magnitude;
    }
}
