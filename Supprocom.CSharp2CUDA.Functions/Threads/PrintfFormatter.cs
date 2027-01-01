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
    // Why: these are fixed IEEE 754 binary64 layout parameters and ISO C printf defaults/radices.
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
        HexBitsPerDigit = 4,
        LongBits = 64,
        IntBits = 32,
        ShortBits = 16,
        CharBits = 8,
        DoubleSignShift = 63;

    private const ulong DoubleImplicitBit = 1UL << DoubleFractionBits;
    private const ulong DoubleFractionMask = DoubleImplicitBit - 1UL;
    private const ulong DoubleSignMask = 1UL << DoubleSignShift;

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
            var width = unchecked((int)ArgumentBits(args[argIndex], ArgumentSizes.Int, "width *"));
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
            var precision = unchecked((int)ArgumentBits(args[argIndex], ArgumentSizes.Int, "precision .*"));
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
            case 'u':
            case 'o':
            case 'x':
            case 'X':
                FormatInteger(dst, spec, value);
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

    private static void FormatInteger(StringBuilder dst, FormatSpec spec, object? value)
    {
        var signed = spec.Conversion is 'd' or 'i';
        var magnitude = IntegerArgument(spec.Length, value, signed);
        var prefix = string.Empty;
        if (signed)
        {
            var negative = unchecked((long)magnitude) < 0;
            magnitude = negative ? unchecked(0UL - magnitude) : magnitude;
            prefix = SignPrefix(negative, spec);
        }

        var digits = spec.Conversion switch
        {
            'o' => Convert.ToString(unchecked((long)magnitude), OctalBase),
            'x' => magnitude.ToString("x", CultureInfo.InvariantCulture),
            'X' => magnitude.ToString("X", CultureInfo.InvariantCulture),
            _ => magnitude.ToString(CultureInfo.InvariantCulture),
        };
        digits = magnitude == 0 && spec is { HasPrecision: true, Precision: 0 } ? string.Empty : digits.PadLeft(spec.Precision, '0');
        if (spec.AltForm && spec.Conversion == 'o' && !digits.StartsWith('0'))
        {
            digits = "0" + digits;
        }
        else if (spec.AltForm && spec.Conversion is 'x' or 'X' && magnitude != 0)
        {
            prefix = spec.Conversion == 'x' ? "0x" : "0X";
        }

        AppendPadded(dst, prefix, digits, spec, zeroPadAllowed: !spec.HasPrecision);
    }

    private static string SignPrefix(bool negative, FormatSpec spec) =>
        negative ? "-" : (spec.PlusSign ? "+" : (spec.SpaceSign ? " " : string.Empty));

    private static void FormatChar(StringBuilder dst, FormatSpec spec, object? value)
    {
        if (spec.Length is not (LengthKind.None or LengthKind.Short or LengthKind.Char))
        {
            throw InvalidArgument("Invalid length modifier for %c.");
        }

        var ch = (char)unchecked((byte)ArgumentBits(value, ArgumentSizes.Int, "%c"));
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

        var address = value switch
        {
            nint v => unchecked((ulong)v),
            nuint v => v,
            _ => throw InvalidArgument("Expected nint or nuint for %p."),
        };

        var body = address == 0 ? "(nil)" : "0x" + address.ToString("x", CultureInfo.InvariantCulture);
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
        var prefix = SignPrefix(negative, spec);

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

        var (mantissa, exp2) = expBits == 0
            ? (fracBits, 1 - DoubleExponentBias - DoubleFractionBits)
            : (DoubleImplicitBit | fracBits, expBits - DoubleExponentBias - DoubleFractionBits);
        AppendPadded(dst, prefix, FormatDecimal(mantissa, exp2, spec, upper), spec, zeroPadAllowed: true);
    }

    // %f, %e and %g of mantissa * 2^exp2.
    private static string FormatDecimal(ulong mantissa, int exp2, FormatSpec spec, bool upper)
    {
        var precision = spec.HasPrecision ? spec.Precision : DefaultFloatPrecision;

        // All the exact digits of the value, the last `scale` of them behind the point.
        var shift = mantissa == 0 ? 0 : exp2;
        var exact = shift >= 0 ? (BigInteger)mantissa << shift : mantissa * BigInteger.Pow(DecimalOddFactor, -shift);
        var scale = shift >= 0 ? 0 : -shift;
        var digits = exact.ToString(CultureInfo.InvariantCulture);
        if (spec.Conversion is 'f' or 'F')
        {
            return BuildFixedFromDigits(RoundDigits(digits, scale - precision), precision, spec.AltForm);
        }

        // %g's precision counts significant digits, at least one.
        var general = spec.Conversion is 'g' or 'G';
        var fraction = general ? Math.Max(precision - 1, 0) : precision;
        var exponent = digits.Length - 1 - scale;
        var rounded = RoundDigits(digits, digits.Length - 1 - fraction);
        if (rounded.Length - 1 > fraction)
        {
            exponent++;
            rounded = rounded[..^1];
        }

        var trim = general && !spec.AltForm;
        if (general && exponent >= GeneralFixedMinExp && exponent <= fraction)
        {
            var text = BuildFixedFromDigits(rounded, fraction - exponent, spec.AltForm);
            return trim && text.Contains('.', StringComparison.Ordinal) ? text.TrimEnd('0').TrimEnd('.') : text;
        }

        var tail = trim ? rounded[1..].TrimEnd('0') : rounded[1..];
        var dot = tail.Length > 0 || spec.AltForm ? "." : string.Empty;
        var expChar = upper ? 'E' : 'e';
        return string.Create(CultureInfo.InvariantCulture, $"{rounded[0]}{dot}{tail}{expChar}{exponent:+00;-00}");
    }

    // digits / 10^drop, rounded half to even; a negative drop appends zeros.
    private static string RoundDigits(string digits, int drop)
    {
        if (drop <= 0)
        {
            return digits + new string('0', -drop);
        }

        var keep = digits.Length - drop;
        if (keep < 0)
        {
            return "0";
        }

        var next = digits[keep];
        var up = next > '5'
            || (next == '5' && (digits.AsSpan(keep + 1).IndexOfAnyExcept('0') >= 0 || (keep > 0 && (digits[keep - 1] & 1) != 0)));
        if (!up)
        {
            return keep == 0 ? "0" : digits[..keep];
        }

        var last = digits.AsSpan(0, keep).LastIndexOfAnyExcept('9');
        return last < 0
            ? "1" + new string('0', keep)
            : digits[..last] + (char)(digits[last] + 1) + new string('0', keep - last - 1);
    }

    private static string BuildFixedFromDigits(string digits, int precision, bool altForm)
    {
        var padded = digits.Length > precision ? digits : new string('0', precision - digits.Length + 1) + digits;
        var split = padded.Length - precision;
        return precision == 0 && !altForm ? padded : $"{padded[..split]}.{padded[split..]}";
    }

    private static string FormatHexFloat(int expBits, ulong fracBits, FormatSpec spec, bool upper)
    {
        var lead = expBits == 0 ? 0 : 1;
        var exponent = expBits == 0 ? (fracBits == 0 ? 0 : 1 - DoubleExponentBias) : expBits - DoubleExponentBias;
        var hex = upper ? "X" : "x";
        string fraction;
        if (spec.HasPrecision && spec.Precision < DoubleHexFractionDigits)
        {
            var dropBits = (DoubleHexFractionDigits - spec.Precision) * HexBitsPerDigit;
            var kept = fracBits >> dropBits;
            var rem = fracBits & ((1UL << dropBits) - 1UL);
            var half = 1UL << (dropBits - 1);
            if (rem > half || (rem == half && (kept & 1UL) != 0))
            {
                kept++;
            }

            var keptBits = spec.Precision * HexBitsPerDigit;
            lead += (int)(kept >> keptBits);

            // UGG override: UGG7001
            // Why: hexadecimal floating-point normalization clamps the leading digit carry from 2 back to 1.
            if (lead > 1)
            {
                lead = 1;
                exponent++;
            }

            fraction = spec.Precision == 0
                ? string.Empty
                : (kept & ((1UL << keptBits) - 1UL)).ToString(hex + spec.Precision.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
        }
        else
        {
            var full = fracBits.ToString(hex + DoubleHexFractionDigits.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
            fraction = spec.HasPrecision ? full + new string('0', spec.Precision - DoubleHexFractionDigits) : full.TrimEnd('0');
        }

        var dot = fraction.Length > 0 || spec.AltForm ? "." : string.Empty;
        var expChar = upper ? 'P' : 'p';
        return string.Create(CultureInfo.InvariantCulture, $"{lead}{dot}{fraction}{expChar}{exponent:+0;-0}");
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

    // The argument as 64 bits, extended from its own type, if the length modifier takes that type.
    [UnnecessaryGuardGuard.GuardBoundary]
    private static long ArgumentBits(object? value, ArgumentSizes wanted, string context = "")
    {
        var (bits, sizes) = value switch
        {
            sbyte v => (v, ArgumentSizes.Int),
            byte v => (v, ArgumentSizes.Int),
            short v => (v, ArgumentSizes.Int),
            ushort v => (v, ArgumentSizes.Int),
            bool v => (v ? 1 : 0, ArgumentSizes.Int),
            char v => (v, ArgumentSizes.Int),
            int v => (v, ArgumentSizes.Int),
            uint v => (v, ArgumentSizes.Int),
            long v => (v, ArgumentSizes.Long | ArgumentSizes.LongLong | ArgumentSizes.Size),
            ulong v => (unchecked((long)v), ArgumentSizes.Long | ArgumentSizes.LongLong | ArgumentSizes.Size),
            nint v => (v, ArgumentSizes.Long | ArgumentSizes.Size),
            nuint v => (unchecked((long)v), ArgumentSizes.Long | ArgumentSizes.Size),
            CLong v => (v.Value, ArgumentSizes.Long),
            CULong v => (unchecked((long)v.Value), ArgumentSizes.Long),
            _ => (0L, ArgumentSizes.None),
        };
        if ((sizes & wanted) != 0)
        {
            return bits;
        }

        throw InvalidArgument(wanted switch
        {
            ArgumentSizes.Int => $"Expected 32-bit integer argument for {context}.",
            ArgumentSizes.Long => "Expected l-sized integer argument.",
            ArgumentSizes.LongLong => "Expected long or ulong argument.",
            _ => "Expected nint, nuint, long, or ulong argument.",
        });
    }

    // The argument cut to the width of the length modifier, then extended to 64 bits again.
    private static ulong IntegerArgument(LengthKind length, object? value, bool signed)
    {
        var bits = length switch
        {
            LengthKind.None => ArgumentBits(value, ArgumentSizes.Int, signed ? "integer specifier" : "unsigned specifier"),
            LengthKind.Short => ArgumentBits(value, ArgumentSizes.Int, signed ? "h specifier" : "h unsigned specifier"),
            LengthKind.Char => ArgumentBits(value, ArgumentSizes.Int, signed ? "hh specifier" : "hh unsigned specifier"),
            LengthKind.Long => ArgumentBits(value, ArgumentSizes.Long),
            LengthKind.LongLong or LengthKind.IntMax => ArgumentBits(value, ArgumentSizes.LongLong),
            LengthKind.Size or LengthKind.PtrDiff => ArgumentBits(value, ArgumentSizes.Size),
            _ => throw InvalidArgument($"Invalid length modifier for {(signed ? "integer" : "unsigned")} specifier."),
        };
        var unused = LongBits - length switch
        {
            LengthKind.None => IntBits,
            LengthKind.Short => ShortBits,
            LengthKind.Char => CharBits,
            _ => LongBits,
        };
        return signed ? unchecked((ulong)(bits << unused >> unused)) : unchecked((ulong)bits) << unused >> unused;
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

    [Flags]
    private enum ArgumentSizes
    {
        None = 0,
        Int = 1,
        Long = 2,
        LongLong = 4,
        Size = 8,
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
