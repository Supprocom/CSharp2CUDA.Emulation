using System.Numerics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact fixed-point accumulator for texture filter and mipmap weighted sums.</summary>
/// <remarks>
/// Holds finite binary32 values scaled by <c>2^(149 + weightShift)</c> so every product is exact with zero
/// intermediate rounding. Seamless cubemap corner terms (mean of 3 texels) are tracked at 3x scale and
/// divided once before rounding to binary32 (ties to even).
/// </remarks>
internal struct TexAccumulator
{
    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754 binary32 exponent/bit layout constants, the 64-bit word geometry covering the
    // 315-bit worst-case exact sum (with 133 bits of headroom), and the 3-texel corner mean divisor.
    private const int
        WordCount = 7,
        WordBits = 64,
        WordShift = 6,
        WordMask = 63,
        MaxBits = 128,
        MinDivideBits = 130,
        CornerDivisor = 3,
        FloatExponentShift = 23,
        FloatExponentMask = 0xFF,
        FloatSubnormalExponent = -149,
        FloatNormalBias = 150,
        SubnormalShiftBase = 149;

    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754 binary32 sign, magnitude, fraction, and implicit leading-bit masks.
    private const uint
        FloatSignMask = 0x80000000U,
        FloatMagnitudeMask = 0x7FFFFFFFU,
        FloatFractionMask = 0x7FFFFFU,
        FloatImplicitBit = 0x800000U;

    private AccWords _pos;
    private AccWords _neg;
    private AccWords _pos3;
    private AccWords _neg3;
    private int _activeCount;
    private bool _allNegZero;
    private bool _hasCorner;
    private bool _hasPosInf;
    private bool _hasNegInf;
    private bool _hasNaN;

    public static TexAccumulator Create() => new() { _allNegZero = true };

    public void AddTerm(float value, ulong weight) => AddTermTo(value, weight, isCorner: false);

    public void AddCornerTerm(float value, ulong weight) => AddTermTo(value, weight, isCorner: true);

    public float Finish(int weightShift)
    {
        if (_hasNaN || (_hasPosInf && _hasNegInf))
        {
            return float.NaN;
        }

        if (_hasPosInf)
        {
            return float.PositiveInfinity;
        }

        if (_hasNegInf)
        {
            return float.NegativeInfinity;
        }

        if (_hasCorner)
        {
            MultiplyByThree(ref _pos);
            MultiplyByThree(ref _neg);
            AddWords(ref _pos, in _pos3);
            AddWords(ref _neg, in _neg3);
        }

        var cmp = CompareWords(in _pos, in _neg);
        if (cmp == 0)
        {
            return _activeCount > 0 && _allNegZero ? -0.0f : 0.0f;
        }

        var negative = cmp < 0;
        AccWords mag = default;
        if (negative)
        {
            SubtractWords(in _neg, in _pos, ref mag);
        }
        else
        {
            SubtractWords(in _pos, in _neg, ref mag);
        }

        var commonExp = FloatSubnormalExponent - weightShift;
        var sticky = false;
        if (_hasCorner)
        {
            commonExp -= DivideByThree(ref mag, out sticky);
        }

        ExtractSignificand(in mag, commonExp, ref sticky, out var sig, out var exp);
        return ExactRounding.ToSingle(negative, sig, exp, sticky, ExactRounding.Mode.NearestEven);
    }

    private void AddTermTo(float value, ulong weight, bool isCorner)
    {
        if (weight == 0)
        {
            return;
        }

        _activeCount++;
        if (float.IsNaN(value))
        {
            _hasNaN = true;
            return;
        }

        if (float.IsInfinity(value))
        {
            if (value > 0.0f)
            {
                _hasPosInf = true;
            }
            else
            {
                _hasNegInf = true;
            }

            return;
        }

        var bits = BitConverter.SingleToUInt32Bits(value);
        if (bits != FloatSignMask)
        {
            _allNegZero = false;
        }

        if ((bits & FloatMagnitudeMask) == 0)
        {
            return;
        }

        var negative = (bits & FloatSignMask) != 0;
        var expField = (int)((bits >> FloatExponentShift) & FloatExponentMask);
        var frac = bits & FloatFractionMask;
        var mantissa = expField == 0 ? frac : frac | FloatImplicitBit;
        var exponent = expField == 0 ? FloatSubnormalExponent : expField - FloatNormalBias;
        var shift = exponent + SubnormalShiftBase;
        if (isCorner)
        {
            _hasCorner = true;
            AddSigned(ref _pos3, ref _neg3, negative, mantissa, shift, weight);
            return;
        }

        AddSigned(ref _pos, ref _neg, negative, mantissa, shift, weight);
    }

    private static void AddSigned(
        ref AccWords pos,
        ref AccWords neg,
        bool negative,
        uint mantissa,
        int shift,
        ulong weight)
    {
        if (negative)
        {
            AddMagnitude(ref neg, mantissa, shift, weight);
        }
        else
        {
            AddMagnitude(ref pos, mantissa, shift, weight);
        }
    }

    private static void AddMagnitude(ref AccWords acc, uint mantissa, int shift, ulong weight)
    {
        var prod = (ulong)mantissa * weight;
        var wordIdx = shift >> WordShift;
        var bitOff = shift & WordMask;
        var lo = prod << bitOff;
        var hi = bitOff == 0 ? 0UL : prod >> (WordBits - bitOff);
        var sum = (UInt128)acc[wordIdx] + lo;
        acc[wordIdx] = (ulong)sum;
        var carry = (ulong)(sum >> WordBits) + hi;
        for (var i = wordIdx + 1; i < WordCount && carry != 0; i++)
        {
            var next = (UInt128)acc[i] + carry;
            acc[i] = (ulong)next;
            carry = (ulong)(next >> WordBits);
        }
    }

    private static void MultiplyByThree(ref AccWords acc)
    {
        ulong carry = 0;
        for (var i = 0; i < WordCount; i++)
        {
            var prod = ((UInt128)acc[i] * CornerDivisor) + carry;
            acc[i] = (ulong)prod;
            carry = (ulong)(prod >> WordBits);
        }
    }

    private static void AddWords(ref AccWords dst, in AccWords src)
    {
        ulong carry = 0;
        for (var i = 0; i < WordCount; i++)
        {
            var sum = (UInt128)dst[i] + src[i] + carry;
            dst[i] = (ulong)sum;
            carry = (ulong)(sum >> WordBits);
        }
    }

    private static int CompareWords(in AccWords left, in AccWords right)
    {
        for (var i = WordCount - 1; i >= 0; i--)
        {
            if (left[i] != right[i])
            {
                return left[i] > right[i] ? 1 : -1;
            }
        }

        return 0;
    }

    private static void SubtractWords(in AccWords larger, in AccWords smaller, ref AccWords diff)
    {
        ulong borrow = 0;
        for (var i = 0; i < WordCount; i++)
        {
            var a = larger[i];
            var b = smaller[i];
            diff[i] = a - b - borrow;
            borrow = a < b || (borrow != 0 && a == b) ? 1UL : 0UL;
        }
    }

    private static int DivideByThree(ref AccWords mag, out bool sticky)
    {
        var bitLen = GetBitLength(in mag);
        var extraShift = bitLen < MinDivideBits ? MinDivideBits - bitLen : 0;
        if (extraShift > 0)
        {
            ShiftLeft(ref mag, extraShift);
        }

        ulong rem = 0;
        for (var i = WordCount - 1; i >= 0; i--)
        {
            var cur = ((UInt128)rem << WordBits) | mag[i];
            mag[i] = (ulong)(cur / CornerDivisor);
            rem = (ulong)(cur % CornerDivisor);
        }

        sticky = rem != 0;
        return extraShift;
    }

    private static void ShiftLeft(ref AccWords mag, int shift)
    {
        var wordShift = shift >> WordShift;
        var bitShift = shift & WordMask;
        for (var i = WordCount - 1; i >= 0; i--)
        {
            var srcIdx = i - wordShift;
            if (srcIdx < 0)
            {
                mag[i] = 0;
                continue;
            }

            var value = mag[srcIdx] << bitShift;
            if (bitShift != 0 && srcIdx > 0)
            {
                value |= mag[srcIdx - 1] >> (WordBits - bitShift);
            }

            mag[i] = value;
        }
    }

    private static void ExtractSignificand(
        in AccWords mag,
        int commonExp,
        ref bool sticky,
        out UInt128 sig,
        out int exp)
    {
        var bitLen = GetBitLength(in mag);
        if (bitLen <= MaxBits)
        {
            sig = ((UInt128)mag[1] << WordBits) | mag[0];
            exp = commonExp;
            return;
        }

        var shift = bitLen - MaxBits;
        var wordShift = shift >> WordShift;
        var bitShift = shift & WordMask;
        for (var i = 0; i < wordShift; i++)
        {
            if (mag[i] != 0)
            {
                sticky = true;
            }
        }

        if (bitShift != 0 && (mag[wordShift] & ((1UL << bitShift) - 1UL)) != 0)
        {
            sticky = true;
        }

        var lo = mag[wordShift] >> bitShift;
        var hi = mag[wordShift + 1] >> bitShift;
        if (bitShift != 0)
        {
            lo |= mag[wordShift + 1] << (WordBits - bitShift);
            if (wordShift + 2 < WordCount)
            {
                hi |= mag[wordShift + 2] << (WordBits - bitShift);
            }
        }

        sig = ((UInt128)hi << WordBits) | lo;
        exp = commonExp + shift;
    }

    private static int GetBitLength(in AccWords acc)
    {
        for (var i = WordCount - 1; i >= 0; i--)
        {
            if (acc[i] != 0)
            {
                return (i * WordBits) + WordBits - BitOperations.LeadingZeroCount(acc[i]);
            }
        }

        return 0;
    }

    [InlineArray(WordCount)]
    private struct AccWords
    {
        private ulong _element0;
    }
}
