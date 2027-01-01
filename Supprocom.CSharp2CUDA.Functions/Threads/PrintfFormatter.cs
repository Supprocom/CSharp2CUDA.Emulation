using System.Globalization;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Culture-independent C/glibc-compatible formatter for <see cref="CudaCalls.printf"/>.
/// Uses exact integer and <see cref="BigInteger"/> arithmetic for IEEE 754 conversions.
/// </summary>
internal static class PrintfFormatter
{
    // UGG override: UGG7001
    // Why: CUDA limits printf to 32 arguments after the format string, and IEEE 754 binary64 has fixed bit layout constants.
    public const int MaxArguments = 32;

    // UGG override: UGG7001
    // Why: these are fixed IEEE 754 binary64 layout parameters, ISO C printf defaults/radices, and the integer log10(2) rational estimate (1233/4096).
    private const int
        DoubleExponentBias = 1023,
        DoubleMaxExponentBits = 0x7FF,
        DoubleFractionBits = 52,
        DoubleHexFractionDigits = 13,
        DefaultFloatPrecision = 6,
        GeneralFixedMinExp = -4,
        DecimalBase = 10,
        DecimalOddFactor = 5,
        OctalBase = 8,
        HexBase = 16,
        HexBitsPerDigit = 4,
        MinExponentDigits = 2,
        MaxIntegerFormatChars = 64,
        DoubleSignShift = 63,
        Log10Of2Numerator = 1233,
        Log10Of2Denominator = 4096;

    private const ulong DoubleImplicitBit = 1UL << DoubleFractionBits;
    private const ulong DoubleFractionMask = DoubleImplicitBit - 1UL;
    private const ulong DoubleSignMask = 1UL << DoubleSignShift;
    private const ulong HexNibbleMask = 0xFUL;

    // UGG override: UGG7001
    // Why: C printf length modifiers j, z, t, and L are fixed by ISO C / CUDA C++.
    private static readonly Dictionary<char, LengthKind> SingleCharLengths = new()
    {
        ['j'] = LengthKind.IntMax,
        ['z'] = LengthKind.Size,
        ['t'] = LengthKind.PtrDiff,
        ['L'] = LengthKind.LongDouble,
    };

    public static string Format(string format, ReadOnlySpan<object?> args)
    {
        var limit = args.Length > MaxArguments ? MaxArguments : args.Length;
        var available = args[..limit];
        var builder = new StringBuilder(format.Length);
        var argIndex = 0;
        var i = 0;

        while (i < format.Length)
        {
            if (format[i] != '%')
            {
                builder.Append(format[i]);
                i++;
                continue;
            }

            if (!TryParseSpec(format, i, out var spec, out var end))
            {
                builder.Append(format.AsSpan(i, end - i));
                i = end;
                continue;
            }

            if (spec.Conversion == '%')
            {
                builder.Append('%');
                i = end;
                continue;
            }

            var needed = 1 + (spec.DynamicWidth ? 1 : 0) + (spec.DynamicPrecision ? 1 : 0);
            if (argIndex + needed > available.Length)
            {
                builder.Append(format.AsSpan(i, end - i));
                i = end;
                continue;
            }

            try
            {
                spec = ResolveDynamic(spec, available, ref argIndex);
                FormatValue(builder, spec, available[argIndex]);
            }
            catch (FormatException ex)
            {
                throw new ArgumentException(ex.Message, nameof(args), ex);
            }
            argIndex++;
            i = end;
        }

        return builder.ToString();
    }

    private static bool TryParseSpec(string format, int start, out FormatSpec spec, out int end)
    {
        spec = default;
        var i = start + 1;
        while (i < format.Length && TryApplyFlag(format[i], ref spec))
        {
            i++;
        }

        ParseWidth(format, ref i, ref spec);
        ParsePrecision(format, ref i, ref spec);
        ParseLength(format, ref i, ref spec);

        if (i >= format.Length || !IsConversion(format[i]))
        {
            end = i < format.Length ? i + 1 : i;
            return false;
        }

        spec.Conversion = format[i];
        end = i + 1;
        return true;
    }

    private static bool TryApplyFlag(char ch, ref FormatSpec spec)
    {
        switch (ch)
        {
            case '-':
                spec.LeftAlign = true;
                return true;
            case '+':
                spec.PlusSign = true;
                return true;
            case ' ':
                spec.SpaceSign = true;
                return true;
            case '#':
                spec.AltForm = true;
                return true;
            case '0':
                spec.ZeroPad = true;
                return true;
            default:
                return false;
        }
    }

    private static void ParseWidth(string format, ref int i, ref FormatSpec spec)
    {
        if (i < format.Length && format[i] == '*')
        {
            spec.DynamicWidth = true;
            i++;
            return;
        }

        var width = 0L;
        while (i < format.Length && format[i] >= '0' && format[i] <= '9')
        {
            width = (width * DecimalBase) + (format[i] - '0');
            if (width > int.MaxValue)
            {
                width = int.MaxValue;
            }

            i++;
        }

        spec.Width = (int)width;
    }

    private static void ParsePrecision(string format, ref int i, ref FormatSpec spec)
    {
        if (i >= format.Length || format[i] != '.')
        {
            return;
        }

        spec.HasPrecision = true;
        i++;
        if (i < format.Length && format[i] == '*')
        {
            spec.DynamicPrecision = true;
            i++;
            return;
        }

        var precision = 0L;
        while (i < format.Length && format[i] >= '0' && format[i] <= '9')
        {
            precision = (precision * DecimalBase) + (format[i] - '0');
            if (precision > int.MaxValue)
            {
                precision = int.MaxValue;
            }

            i++;
        }

        spec.Precision = (int)precision;
    }

    private static void ParseLength(string format, ref int i, ref FormatSpec spec)
    {
        if (i >= format.Length)
        {
            spec.Length = LengthKind.None;
            return;
        }

        var remaining = format.AsSpan(i);
        if (remaining.StartsWith("hh", StringComparison.Ordinal))
        {
            spec.Length = LengthKind.Char;
            i += "hh".Length;
            return;
        }

        if (format[i] == 'h')
        {
            spec.Length = LengthKind.Short;
            i++;
            return;
        }

        if (remaining.StartsWith("ll", StringComparison.Ordinal))
        {
            spec.Length = LengthKind.LongLong;
            i += "ll".Length;
            return;
        }

        if (format[i] == 'l')
        {
            spec.Length = LengthKind.Long;
            i++;
            return;
        }

        if (SingleCharLengths.TryGetValue(format[i], out var length))
        {
            spec.Length = length;
            i++;
            return;
        }

        spec.Length = LengthKind.None;
    }

    private static bool IsConversion(char ch) =>
        ch is 'd' or 'i' or 'u' or 'o' or 'x' or 'X' or 'f' or 'F' or 'e' or 'E' or 'g' or 'G' or 'a' or 'A' or 'c' or 's' or 'p' or '%';

    private static FormatSpec ResolveDynamic(FormatSpec spec, ReadOnlySpan<object?> args, ref int argIndex)
    {
        if (spec.DynamicWidth)
        {
            var width = unchecked((int)ExtractInt32(args[argIndex], "width *"));
            argIndex++;
            if (width < 0)
            {
                if (width == int.MinValue)
                {
                    throw new OverflowException("Dynamic printf width int.MinValue cannot be negated.");
                }

                spec.LeftAlign = true;
                spec.Width = -width;
            }
            else
            {
                spec.Width = width;
            }
        }

        if (spec.DynamicPrecision)
        {
            var precision = unchecked((int)ExtractInt32(args[argIndex], "precision .*"));
            argIndex++;
            if (precision < 0)
            {
                spec.HasPrecision = false;
                spec.Precision = 0;
            }
            else
            {
                spec.HasPrecision = true;
                spec.Precision = precision;
            }
        }

        return spec;
    }

    private static void FormatValue(StringBuilder dst, FormatSpec spec, object? value)
    {
        switch (spec.Conversion)
        {
            case 'd':
            case 'i':
                FormatSignedInteger(dst, spec, value);
                break;
            case 'u':
            case 'o':
            case 'x':
            case 'X':
                FormatUnsignedInteger(dst, spec, value);
                break;
            case 'c':
                FormatChar(dst, spec, value);
                break;
            case 's':
                FormatString(dst, spec, value);
                break;
            case 'p':
                FormatPointer(dst, spec, value);
                break;
            default:
                FormatFloating(dst, spec, value);
                break;
        }
    }

    private static void FormatSignedInteger(StringBuilder dst, FormatSpec spec, object? value)
    {
        var signed = ExtractSigned(spec.Length, value);
        var negative = signed < 0;
        var magnitude = negative ? unchecked((ulong)(-(signed + 1)) + 1UL) : (ulong)signed;
        var prefix = negative ? "-" : (spec.PlusSign ? "+" : (spec.SpaceSign ? " " : string.Empty));
        var digits = FormatIntegerDigits(magnitude, DecimalBase, upper: false, spec);
        AppendPadded(dst, prefix, digits, spec, zeroPadAllowed: !spec.HasPrecision);
    }

    private static void FormatUnsignedInteger(StringBuilder dst, FormatSpec spec, object? value)
    {
        var unsigned = ExtractUnsigned(spec.Length, value);
        var (radix, upper, altPrefix) = spec.Conversion switch
        {
            'o' => (OctalBase, false, "0"),
            'x' => (HexBase, false, "0x"),
            'X' => (HexBase, true, "0X"),
            _ => (DecimalBase, false, string.Empty),
        };

        var digits = FormatIntegerDigits(unsigned, radix, upper, spec);
        var prefix = string.Empty;
        if (spec.AltForm)
        {
            if (spec.Conversion == 'o')
            {
                if (digits.Length == 0 || digits[0] != '0')
                {
                    digits = "0" + digits;
                }
            }
            else if (unsigned != 0 && altPrefix.Length > 0)
            {
                prefix = altPrefix;
            }
        }

        AppendPadded(dst, prefix, digits, spec, zeroPadAllowed: !spec.HasPrecision);
    }

    private static string FormatIntegerDigits(ulong value, int radix, bool upper, FormatSpec spec)
    {
        if (value == 0 && spec.HasPrecision && spec.Precision == 0)
        {
            return string.Empty;
        }

        var raw = FormatUInt64Base(value, (uint)radix, upper);
        if (spec.HasPrecision && spec.Precision > raw.Length)
        {
            return new string('0', spec.Precision - raw.Length) + raw;
        }

        return raw;
    }

    private static void FormatChar(StringBuilder dst, FormatSpec spec, object? value)
    {
        if (spec.Length is not (LengthKind.None or LengthKind.Short or LengthKind.Char))
        {
            throw InvalidArgument("Invalid length modifier for %c.");
        }

        var ch = (char)(byte)ExtractInt32(value, "%c");
        AppendPadded(dst, string.Empty, ch.ToString(), spec, zeroPadAllowed: false);
    }

    [UnnecessaryGuardGuard.GuardBoundary]
    private static void FormatString(StringBuilder dst, FormatSpec spec, object? value)
    {
        if (spec.Length != LengthKind.None)
        {
            throw InvalidArgument("Invalid length modifier for %s.");
        }

        if (value is string s)
        {
            var text = spec.HasPrecision && spec.Precision < s.Length ? s[..spec.Precision] : s;
            AppendPadded(dst, string.Empty, text, spec, zeroPadAllowed: false);
            return;
        }

        if (value is not null)
        {
            throw InvalidArgument("Expected string or null for %s.");
        }

        const string nullText = "(null)";
        var nullOutput = spec.HasPrecision && spec.Precision < nullText.Length ? string.Empty : nullText;
        AppendPadded(dst, string.Empty, nullOutput, spec, zeroPadAllowed: false);
    }

    [UnnecessaryGuardGuard.GuardBoundary]
    private static void FormatPointer(StringBuilder dst, FormatSpec spec, object? value)
    {
        if (spec.Length != LengthKind.None)
        {
            throw InvalidArgument("Invalid length modifier for %p.");
        }

        ulong address;
        if (value is nint ni)
        {
            address = unchecked((ulong)ni);
        }
        else if (value is nuint nui)
        {
            address = nui;
        }
        else
        {
            throw InvalidArgument("Expected nint or nuint for %p.");
        }

        var body = address == 0 ? "(nil)" : "0x" + FormatUInt64Base(address, HexBase, upper: false);
        AppendPadded(dst, string.Empty, body, spec, zeroPadAllowed: false);
    }

    [UnnecessaryGuardGuard.GuardBoundary]
    private static void FormatFloating(StringBuilder dst, FormatSpec spec, object? value)
    {
        if (spec.Length is not (LengthKind.None or LengthKind.LongDouble))
        {
            throw InvalidArgument($"Invalid length modifier for %{spec.Conversion}.");
        }

        double number;
        if (value is double d)
        {
            number = d;
        }
        else if (value is float f)
        {
            number = f;
        }
        else
        {
            throw InvalidArgument($"Expected double or float for %{spec.Conversion}.");
        }

        var bits = BitConverter.DoubleToUInt64Bits(number);
        var negative = (bits & DoubleSignMask) != 0;
        var expBits = (int)((bits >> DoubleFractionBits) & DoubleMaxExponentBits);
        var fracBits = bits & DoubleFractionMask;
        var upper = spec.Conversion is 'F' or 'E' or 'G' or 'A';
        var prefix = negative ? "-" : (spec.PlusSign ? "+" : (spec.SpaceSign ? " " : string.Empty));

        if (expBits == DoubleMaxExponentBits)
        {
            var special = fracBits != 0 ? (upper ? "NAN" : "nan") : (upper ? "INF" : "inf");
            AppendPadded(dst, prefix, special, spec, zeroPadAllowed: false);
            return;
        }

        if (spec.Conversion is 'a' or 'A')
        {
            var hexPrefix = upper ? "0X" : "0x";
            var hexBody = FormatHexFloat(expBits, fracBits, spec, upper);
            AppendPadded(dst, prefix + hexPrefix, hexBody, spec, zeroPadAllowed: true);
            return;
        }

        var body = spec.Conversion switch
        {
            'f' or 'F' => FormatFixed(expBits, fracBits, spec),
            'e' or 'E' => FormatScientific(expBits, fracBits, spec, upper),
            _ => FormatGeneral(expBits, fracBits, spec, upper),
        };

        AppendPadded(dst, prefix, body, spec, zeroPadAllowed: true);
    }

    private static string FormatFixed(int expBits, ulong fracBits, FormatSpec spec)
    {
        var precision = spec.HasPrecision ? spec.Precision : DefaultFloatPrecision;
        if (expBits == 0 && fracBits == 0)
        {
            return FormatZeroDecimal(precision, spec.AltForm);
        }

        var (mantissa, exp2) = DecodeFiniteNonZero(expBits, fracBits);
        var rounded = RoundScaled(mantissa, exp2, precision);
        var digits = rounded.ToString(CultureInfo.InvariantCulture);
        return BuildFixedFromDigits(digits, precision, spec.AltForm);
    }

    private static string FormatScientific(int expBits, ulong fracBits, FormatSpec spec, bool upper)
    {
        var precision = spec.HasPrecision ? spec.Precision : DefaultFloatPrecision;
        if (expBits == 0 && fracBits == 0)
        {
            return FormatZeroDecimal(precision, spec.AltForm) + (upper ? "E+00" : "e+00");
        }

        var (mantissa, exp2) = DecodeFiniteNonZero(expBits, fracBits);
        var (digits, exponent) = RoundScientificDigits(mantissa, exp2, precision);
        return BuildScientificFromDigits(digits, precision, exponent, spec.AltForm, upper, trimZeros: false);
    }

    private static string FormatGeneral(int expBits, ulong fracBits, FormatSpec spec, bool upper)
    {
        var rawPrecision = spec.HasPrecision ? spec.Precision : DefaultFloatPrecision;
        var sig = rawPrecision == 0 ? 1 : rawPrecision;
        if (expBits == 0 && fracBits == 0)
        {
            var zeroDigits = spec.AltForm ? sig - 1 : 0;
            return FormatZeroDecimal(zeroDigits, spec.AltForm);
        }

        var (mantissa, exp2) = DecodeFiniteNonZero(expBits, fracBits);
        var (digits, exponent) = RoundScientificDigits(mantissa, exp2, sig - 1);
        if (exponent < GeneralFixedMinExp || exponent >= sig)
        {
            return BuildScientificFromDigits(digits, sig - 1, exponent, spec.AltForm, upper, trimZeros: !spec.AltForm);
        }

        var fixedPrecision = sig - 1 - exponent;
        var fixedRounded = RoundScaled(mantissa, exp2, fixedPrecision);
        var fixedDigits = fixedRounded.ToString(CultureInfo.InvariantCulture);
        var result = BuildFixedFromDigits(fixedDigits, fixedPrecision, spec.AltForm);
        return spec.AltForm ? result : TrimTrailingFractionZeros(result);
    }

    private static string FormatHexFloat(int expBits, ulong fracBits, FormatSpec spec, bool upper)
    {
        var expChar = upper ? 'P' : 'p';
        var hexDigits = upper ? "0123456789ABCDEF" : "0123456789abcdef";

        if (expBits == 0 && fracBits == 0)
        {
            var zeroFrac = spec.HasPrecision && spec.Precision > 0
                ? "." + new string('0', spec.Precision)
                : (spec.AltForm ? "." : string.Empty);
            return $"0{zeroFrac}{expChar}+0";
        }

        var lead = expBits == 0 ? 0 : 1;
        var exponent = expBits == 0 ? 1 - DoubleExponentBias : expBits - DoubleExponentBias;
        var fracText = FormatHexFraction(ref lead, ref exponent, fracBits, spec, hexDigits);
        var dot = fracText.Length > 0 || spec.AltForm ? "." : string.Empty;
        var expSign = exponent < 0 ? '-' : '+';
        var expAbs = exponent < 0 ? -exponent : exponent;
        return $"{lead}{dot}{fracText}{expChar}{expSign}{FormatUInt64Base((ulong)expAbs, DecimalBase, upper: false)}";
    }

    private static string FormatHexFraction(ref int lead, ref int exponent, ulong fracBits, FormatSpec spec, string hexDigits)
    {
        if (spec.HasPrecision && spec.Precision < DoubleHexFractionDigits)
        {
            var dropBits = (DoubleHexFractionDigits - spec.Precision) * HexBitsPerDigit;
            var kept = fracBits >> dropBits;
            var rem = fracBits & ((1UL << dropBits) - 1UL);
            var half = 1UL << (dropBits - 1);
            if (rem > half || (rem == half && ((spec.Precision == 0 ? (ulong)lead : kept) & 1UL) != 0))
            {
                kept++;
            }

            if (spec.Precision == 0)
            {
                lead += (int)kept;
                NormalizeHexLead(ref lead, ref exponent);
                return string.Empty;
            }

            var carryLimit = 1UL << (spec.Precision * HexBitsPerDigit);
            if (kept >= carryLimit)
            {
                kept = 0;
                lead++;
                NormalizeHexLead(ref lead, ref exponent);
            }

            return BuildHexNibbleString(kept, spec.Precision, hexDigits);
        }

        var full = BuildHexNibbleString(fracBits, DoubleHexFractionDigits, hexDigits);
        if (!spec.HasPrecision)
        {
            var end = full.Length;
            while (end > 0 && full[end - 1] == '0')
            {
                end--;
            }

            return full[..end];
        }

        return spec.Precision > DoubleHexFractionDigits
            ? full + new string('0', spec.Precision - DoubleHexFractionDigits)
            : full;
    }

    private static void NormalizeHexLead(ref int lead, ref int exponent)
    {
        // UGG override: UGG7001
        // Why: hexadecimal floating-point normalization clamps the leading digit carry from 2 back to 1.
        if (lead > 1)
        {
            lead = 1;
            exponent++;
        }
    }

    private static string BuildHexNibbleString(ulong value, int count, string hexDigits)
    {
        var chars = new char[count];
        for (var i = count - 1; i >= 0; i--)
        {
            chars[i] = hexDigits[(int)(value & HexNibbleMask)];
            value >>= HexBitsPerDigit;
        }

        return new string(chars);
    }

    private static (ulong Mantissa, int Exp2) DecodeFiniteNonZero(int expBits, ulong fracBits) =>
        expBits == 0
            ? (fracBits, 1 - DoubleExponentBias - DoubleFractionBits)
            : (DoubleImplicitBit | fracBits, expBits - DoubleExponentBias - DoubleFractionBits);

    private static (string Digits, int Exponent) RoundScientificDigits(ulong mantissa, int exp2, int fracPrecision)
    {
        var exponent = ComputeBase10Exponent(mantissa, exp2);
        var rounded = RoundScaled(mantissa, exp2, fracPrecision - exponent);
        var digits = rounded.ToString(CultureInfo.InvariantCulture);
        if (digits.Length > fracPrecision + 1)
        {
            exponent++;
            digits = "1" + new string('0', fracPrecision);
        }

        return (digits, exponent);
    }

    private static int ComputeBase10Exponent(ulong mantissa, int exp2)
    {
        var topBit = exp2 + BitOperations.Log2(mantissa);
        var scaled = topBit * (long)Log10Of2Numerator;
        var exponent = (int)(scaled >= 0
            ? scaled / Log10Of2Denominator
            : (scaled - (Log10Of2Denominator - 1)) / Log10Of2Denominator);

        while (CompareToPow10(mantissa, exp2, exponent + 1) >= 0)
        {
            exponent++;
        }

        while (CompareToPow10(mantissa, exp2, exponent) < 0)
        {
            exponent--;
        }

        return exponent;
    }

    private static int CompareToPow10(ulong mantissa, int exp2, int power)
    {
        BigInteger lhs;
        BigInteger rhs;
        var shift = exp2 - power;
        if (power >= 0)
        {
            lhs = mantissa;
            rhs = BigInteger.Pow(DecimalOddFactor, power);
        }
        else
        {
            lhs = (BigInteger)mantissa * BigInteger.Pow(DecimalOddFactor, -power);
            rhs = BigInteger.One;
        }

        if (shift >= 0)
        {
            lhs <<= shift;
        }
        else
        {
            rhs <<= -shift;
        }

        return lhs.CompareTo(rhs);
    }

    private static BigInteger RoundScaled(ulong mantissa, int exp2, int scalePow10)
    {
        BigInteger numerator = mantissa;
        var shift = exp2 + scalePow10;
        if (scalePow10 >= 0)
        {
            numerator *= BigInteger.Pow(DecimalOddFactor, scalePow10);
            return shift >= 0 ? numerator << shift : ShiftRightRoundEven(numerator, -shift);
        }

        var denominator = BigInteger.Pow(DecimalOddFactor, -scalePow10);
        if (shift >= 0)
        {
            numerator <<= shift;
        }
        else
        {
            denominator <<= -shift;
        }

        return DivideRoundEven(numerator, denominator);
    }

    private static BigInteger ShiftRightRoundEven(BigInteger numerator, int shift)
    {
        var quotient = numerator >> shift;
        var remainder = numerator - (quotient << shift);
        var half = BigInteger.One << (shift - 1);
        var cmp = remainder.CompareTo(half);
        if (cmp > 0 || (cmp == 0 && !quotient.IsEven))
        {
            quotient += BigInteger.One;
        }

        return quotient;
    }

    private static BigInteger DivideRoundEven(BigInteger numerator, BigInteger denominator)
    {
        var quotient = BigInteger.DivRem(numerator, denominator, out var remainder);
        var twiceRem = remainder << 1;
        var cmp = twiceRem.CompareTo(denominator);
        if (cmp > 0 || (cmp == 0 && !quotient.IsEven))
        {
            quotient += BigInteger.One;
        }

        return quotient;
    }

    private static string BuildFixedFromDigits(string digits, int precision, bool altForm)
    {
        if (precision == 0)
        {
            return altForm ? digits + "." : digits;
        }

        if (digits.Length <= precision)
        {
            return "0." + new string('0', precision - digits.Length) + digits;
        }

        var split = digits.Length - precision;
        return digits[..split] + "." + digits[split..];
    }

    private static string BuildScientificFromDigits(
        string digits, int fracPrecision, int exponent, bool altForm, bool upper, bool trimZeros)
    {
        var lead = digits[0];
        var frac = fracPrecision > 0 ? digits[1..] : string.Empty;
        if (trimZeros)
        {
            var end = frac.Length;
            while (end > 0 && frac[end - 1] == '0')
            {
                end--;
            }

            frac = frac[..end];
        }

        var dot = frac.Length > 0 || altForm ? "." : string.Empty;
        var expChar = upper ? 'E' : 'e';
        var expSign = exponent < 0 ? '-' : '+';
        var expAbs = exponent < 0 ? -exponent : exponent;
        var expText = FormatUInt64Base((ulong)expAbs, DecimalBase, upper: false);
        if (expText.Length < MinExponentDigits)
        {
            expText = "0" + expText;
        }

        return $"{lead}{dot}{frac}{expChar}{expSign}{expText}";
    }

    private static string TrimTrailingFractionZeros(string text)
    {
        var dot = text.IndexOf('.', StringComparison.Ordinal);
        if (dot < 0)
        {
            return text;
        }

        var firstFractionDigit = dot + 1;
        var end = text.Length;
        while (end > firstFractionDigit && text[end - 1] == '0')
        {
            end--;
        }

        return end == firstFractionDigit ? text[..dot] : text[..end];
    }

    private static string FormatZeroDecimal(int precision, bool altForm)
    {
        if (precision > 0)
        {
            return "0." + new string('0', precision);
        }

        return altForm ? "0." : "0";
    }

    private static void AppendPadded(StringBuilder dst, string prefix, string body, FormatSpec spec, bool zeroPadAllowed)
    {
        var total = prefix.Length + body.Length;
        var pad = spec.Width > total ? spec.Width - total : 0;
        if (spec.LeftAlign)
        {
            dst.Append(prefix).Append(body).Append(' ', pad);
        }
        else if (zeroPadAllowed && spec.ZeroPad)
        {
            dst.Append(prefix).Append('0', pad).Append(body);
        }
        else
        {
            dst.Append(' ', pad).Append(prefix).Append(body);
        }
    }

    private static string FormatUInt64Base(ulong value, uint radix, bool upper)
    {
        if (value == 0)
        {
            return "0";
        }

        var digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
        Span<char> buffer = stackalloc char[MaxIntegerFormatChars];
        var index = buffer.Length;
        while (value != 0)
        {
            index--;
            buffer[index] = digits[(int)(value % radix)];
            value /= radix;
        }

        return new string(buffer[index..]);
    }

    [UnnecessaryGuardGuard.GuardBoundary]
    private static uint ExtractInt32(object? value, string context)
    {
        if (value is sbyte sb)
        {
            return unchecked((uint)(int)sb);
        }

        if (value is byte b)
        {
            return b;
        }

        if (value is short s)
        {
            return unchecked((uint)(int)s);
        }

        if (value is ushort us)
        {
            return us;
        }

        if (value is bool flag)
        {
            return flag ? 1u : 0u;
        }

        if (value is char ch)
        {
            return ch;
        }

        if (value is int i)
        {
            return unchecked((uint)i);
        }

        if (value is uint ui)
        {
            return ui;
        }

        throw InvalidArgument($"Expected 32-bit integer argument for {context}.");
    }

    private static long ExtractSigned(LengthKind length, object? value) => length switch
    {
        LengthKind.None => unchecked((int)ExtractInt32(value, "integer specifier")),
        LengthKind.Short => unchecked((short)(ushort)ExtractInt32(value, "h specifier")),
        LengthKind.Char => unchecked((sbyte)(byte)ExtractInt32(value, "hh specifier")),
        LengthKind.Long => ExtractLongLength(value),
        LengthKind.LongLong or LengthKind.IntMax => ExtractLongLong(value),
        LengthKind.Size or LengthKind.PtrDiff => ExtractSizeLength(value),
        _ => throw InvalidArgument("Invalid length modifier for integer specifier."),
    };

    private static ulong ExtractUnsigned(LengthKind length, object? value) => length switch
    {
        LengthKind.None => ExtractInt32(value, "unsigned specifier"),
        LengthKind.Short => (ushort)ExtractInt32(value, "h unsigned specifier"),
        LengthKind.Char => (byte)ExtractInt32(value, "hh unsigned specifier"),
        LengthKind.Long => unchecked((ulong)ExtractLongLength(value)),
        LengthKind.LongLong or LengthKind.IntMax => unchecked((ulong)ExtractLongLong(value)),
        LengthKind.Size or LengthKind.PtrDiff => unchecked((ulong)ExtractSizeLength(value)),
        _ => throw InvalidArgument("Invalid length modifier for unsigned specifier."),
    };

    [UnnecessaryGuardGuard.GuardBoundary]
    private static long ExtractLongLength(object? value)
    {
        if (value is CLong cl)
        {
            return cl.Value;
        }

        if (value is CULong cul)
        {
            return unchecked((long)cul.Value);
        }

        if (value is long l)
        {
            return l;
        }

        if (value is ulong ul)
        {
            return unchecked((long)ul);
        }

        if (value is nint ni)
        {
            return ni;
        }

        if (value is nuint nui)
        {
            return unchecked((long)nui);
        }

        throw InvalidArgument("Expected l-sized integer argument.");
    }

    [UnnecessaryGuardGuard.GuardBoundary]
    private static long ExtractLongLong(object? value)
    {
        if (value is long l)
        {
            return l;
        }

        if (value is ulong ul)
        {
            return unchecked((long)ul);
        }

        throw InvalidArgument("Expected long or ulong argument.");
    }

    [UnnecessaryGuardGuard.GuardBoundary]
    private static long ExtractSizeLength(object? value)
    {
        if (value is nint ni)
        {
            return ni;
        }

        if (value is nuint nui)
        {
            return unchecked((long)nui);
        }

        if (value is long l)
        {
            return l;
        }

        if (value is ulong ul)
        {
            return unchecked((long)ul);
        }

        throw InvalidArgument("Expected nint, nuint, long, or ulong argument.");
    }

    private static FormatException InvalidArgument(string message) => new(message);

    private enum LengthKind
    {
        None,
        Char,
        Short,
        Long,
        LongLong,
        IntMax,
        Size,
        PtrDiff,
        LongDouble,
    }

    private struct FormatSpec
    {
        public bool LeftAlign;
        public bool PlusSign;
        public bool SpaceSign;
        public bool AltForm;
        public bool ZeroPad;
        public bool DynamicWidth;
        public bool HasPrecision;
        public bool DynamicPrecision;
        public int Width;
        public int Precision;
        public LengthKind Length;
        public char Conversion;
    }
}
