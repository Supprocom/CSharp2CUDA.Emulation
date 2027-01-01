using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatMathTests
{
    private const int InputCount = 65536;
    private const ushort HalfCanonicalNan = 0x7E00;
    private const ushort BFloat16CanonicalNan = 0x7FC0;
    private const ushort BFloat16Infinity = 0x7F80;
    private const ushort MagnitudeMask = 0x7FFF;

    // A double result this many double ulps or less from a rounding border of the format is not trusted.
    // It covers the error of the System.Math functions used below (glibc's largest, tanh, stays under 3 ulps).
    private const int UncertainUlps = 4;

    private static readonly SmallFormat HalfFormat = new(10, -14, 0x7C00, HalfCanonicalNan);
    private static readonly SmallFormat BFloat16Format = new(7, -126, BFloat16Infinity, BFloat16CanonicalNan);

    [Theory]
    [InlineData("ceil")]
    [InlineData("floor")]
    [InlineData("rint")]
    [InlineData("trunc")]
    [InlineData("exp")]
    [InlineData("exp2")]
    [InlineData("exp10")]
    [InlineData("log")]
    [InlineData("log2")]
    [InlineData("log10")]
    [InlineData("sqrt")]
    [InlineData("rsqrt")]
    [InlineData("rcp")]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("tanh")]
    public void HalfFunctionsMatchIndependentResultsOverAllInputs(string name)
    {
        var function = GetHalfFunction(name);
        AssertAllInputs(name, HalfFormat, bits => (double)HalfFrom(bits), bits => HalfBits(function(HalfFrom(bits))));
    }

    [Theory]
    [InlineData("ceil")]
    [InlineData("floor")]
    [InlineData("rint")]
    [InlineData("trunc")]
    [InlineData("exp")]
    [InlineData("exp2")]
    [InlineData("exp10")]
    [InlineData("log")]
    [InlineData("log2")]
    [InlineData("log10")]
    [InlineData("sqrt")]
    [InlineData("rsqrt")]
    [InlineData("rcp")]
    [InlineData("sin")]
    [InlineData("cos")]
    [InlineData("tanh")]
    public void BFloat16FunctionsMatchIndependentResultsOverAllInputs(string name)
    {
        var function = GetBFloat16Function(name);
        AssertAllInputs(
            name,
            BFloat16Format,
            bits => BitConverter.Int32BitsToSingle(bits << 16),
            bits => function(new BFloat16(bits)).Bits);
    }

    [Fact]
    public void TableRowsMatchExpectedBits()
    {
        Assert.Equal((ushort)0x4000, HalfBits(CudaCalls.hrint(HalfFrom(0x4100))));
        Assert.Equal((ushort)0x8000, HalfBits(CudaCalls.hceil(HalfFrom(0xB800))));
        Assert.Equal((ushort)0x3555, HalfBits(CudaCalls.hrcp(HalfFrom(0x4200))));
        Assert.Equal((ushort)0x3DA8, HalfBits(CudaCalls.hsqrt(HalfFrom(0x4000))));
        Assert.Equal((ushort)0x3EAB, CudaCalls.hrcp(new BFloat16(0x4040)).Bits);
        Assert.Equal((ushort)0x3FB5, CudaCalls.hsqrt(new BFloat16(0x4000)).Bits);
        Assert.Equal((ushort)0x8000, HalfBits(CudaCalls.hsqrt(HalfFrom(0x8000))));
        Assert.Equal((ushort)0xFC00, HalfBits(CudaCalls.hlog(HalfFrom(0x0000))));
    }

    [Fact]
    public void HalfTanhApproxAndPairFormsMatchScalarFunctions()
    {
        for (var i = 0; i < InputCount; i++)
        {
            var h = HalfFrom((ushort)i);
            var hOther = HalfFrom((ushort)((i * 257) ^ 0x5A3C));
            AssertHalfEqual(CudaCalls.htanh(h), CudaCalls.htanh_approx(h));
            AssertPairMatch(CudaCalls.h2ceil(new Half2(h, hOther)), CudaCalls.hceil(h), CudaCalls.hceil(hOther));
            AssertPairMatch(CudaCalls.h2cos(new Half2(h, hOther)), CudaCalls.hcos(h), CudaCalls.hcos(hOther));
            AssertPairMatch(CudaCalls.h2exp(new Half2(h, hOther)), CudaCalls.hexp(h), CudaCalls.hexp(hOther));
            AssertPairMatch(CudaCalls.h2exp10(new Half2(h, hOther)), CudaCalls.hexp10(h), CudaCalls.hexp10(hOther));
            AssertPairMatch(CudaCalls.h2exp2(new Half2(h, hOther)), CudaCalls.hexp2(h), CudaCalls.hexp2(hOther));
            AssertPairMatch(CudaCalls.h2floor(new Half2(h, hOther)), CudaCalls.hfloor(h), CudaCalls.hfloor(hOther));
            AssertPairMatch(CudaCalls.h2log(new Half2(h, hOther)), CudaCalls.hlog(h), CudaCalls.hlog(hOther));
            AssertPairMatch(CudaCalls.h2log10(new Half2(h, hOther)), CudaCalls.hlog10(h), CudaCalls.hlog10(hOther));
            AssertPairMatch(CudaCalls.h2log2(new Half2(h, hOther)), CudaCalls.hlog2(h), CudaCalls.hlog2(hOther));
            AssertPairMatch(CudaCalls.h2rcp(new Half2(h, hOther)), CudaCalls.hrcp(h), CudaCalls.hrcp(hOther));
            AssertPairMatch(CudaCalls.h2rint(new Half2(h, hOther)), CudaCalls.hrint(h), CudaCalls.hrint(hOther));
            AssertPairMatch(CudaCalls.h2rsqrt(new Half2(h, hOther)), CudaCalls.hrsqrt(h), CudaCalls.hrsqrt(hOther));
            AssertPairMatch(CudaCalls.h2sin(new Half2(h, hOther)), CudaCalls.hsin(h), CudaCalls.hsin(hOther));
            AssertPairMatch(CudaCalls.h2sqrt(new Half2(h, hOther)), CudaCalls.hsqrt(h), CudaCalls.hsqrt(hOther));
            AssertPairMatch(CudaCalls.h2tanh(new Half2(h, hOther)), CudaCalls.htanh(h), CudaCalls.htanh(hOther));
            AssertPairMatch(CudaCalls.h2tanh_approx(new Half2(h, hOther)), CudaCalls.htanh_approx(h), CudaCalls.htanh_approx(hOther));
            AssertPairMatch(CudaCalls.h2trunc(new Half2(h, hOther)), CudaCalls.htrunc(h), CudaCalls.htrunc(hOther));
        }
    }

    [Fact]
    public void BFloat16TanhApproxAndPairFormsMatchScalarFunctions()
    {
        for (var i = 0; i < InputCount; i++)
        {
            var bf = new BFloat16((ushort)i);
            var bfOther = new BFloat16((ushort)((i * 257) ^ 0x5A3C));
            AssertBFloat16Equal(CudaCalls.htanh(bf), CudaCalls.htanh_approx(bf));
            AssertPairMatch(CudaCalls.h2ceil(new BFloat16x2(bf, bfOther)), CudaCalls.hceil(bf), CudaCalls.hceil(bfOther));
            AssertPairMatch(CudaCalls.h2cos(new BFloat16x2(bf, bfOther)), CudaCalls.hcos(bf), CudaCalls.hcos(bfOther));
            AssertPairMatch(CudaCalls.h2exp(new BFloat16x2(bf, bfOther)), CudaCalls.hexp(bf), CudaCalls.hexp(bfOther));
            AssertPairMatch(CudaCalls.h2exp10(new BFloat16x2(bf, bfOther)), CudaCalls.hexp10(bf), CudaCalls.hexp10(bfOther));
            AssertPairMatch(CudaCalls.h2exp2(new BFloat16x2(bf, bfOther)), CudaCalls.hexp2(bf), CudaCalls.hexp2(bfOther));
            AssertPairMatch(CudaCalls.h2floor(new BFloat16x2(bf, bfOther)), CudaCalls.hfloor(bf), CudaCalls.hfloor(bfOther));
            AssertPairMatch(CudaCalls.h2log(new BFloat16x2(bf, bfOther)), CudaCalls.hlog(bf), CudaCalls.hlog(bfOther));
            AssertPairMatch(CudaCalls.h2log10(new BFloat16x2(bf, bfOther)), CudaCalls.hlog10(bf), CudaCalls.hlog10(bfOther));
            AssertPairMatch(CudaCalls.h2log2(new BFloat16x2(bf, bfOther)), CudaCalls.hlog2(bf), CudaCalls.hlog2(bfOther));
            AssertPairMatch(CudaCalls.h2rcp(new BFloat16x2(bf, bfOther)), CudaCalls.hrcp(bf), CudaCalls.hrcp(bfOther));
            AssertPairMatch(CudaCalls.h2rint(new BFloat16x2(bf, bfOther)), CudaCalls.hrint(bf), CudaCalls.hrint(bfOther));
            AssertPairMatch(CudaCalls.h2rsqrt(new BFloat16x2(bf, bfOther)), CudaCalls.hrsqrt(bf), CudaCalls.hrsqrt(bfOther));
            AssertPairMatch(CudaCalls.h2sin(new BFloat16x2(bf, bfOther)), CudaCalls.hsin(bf), CudaCalls.hsin(bfOther));
            AssertPairMatch(CudaCalls.h2sqrt(new BFloat16x2(bf, bfOther)), CudaCalls.hsqrt(bf), CudaCalls.hsqrt(bfOther));
            AssertPairMatch(CudaCalls.h2tanh(new BFloat16x2(bf, bfOther)), CudaCalls.htanh(bf), CudaCalls.htanh(bfOther));
            AssertPairMatch(CudaCalls.h2tanh_approx(new BFloat16x2(bf, bfOther)), CudaCalls.htanh_approx(bf), CudaCalls.htanh_approx(bfOther));
            AssertPairMatch(CudaCalls.h2trunc(new BFloat16x2(bf, bfOther)), CudaCalls.htrunc(bf), CudaCalls.htrunc(bfOther));
        }
    }

    private static void AssertAllInputs(string name, SmallFormat format, Func<ushort, double> valueOf, Func<ushort, ushort> resultOf)
    {
        var oracle = GetOracle(name);
        var wrong = 0;
        var fromBinary128 = 0;
        var first = string.Empty;
        for (var i = 0; i < InputCount; i++)
        {
            var input = (ushort)i;
            var expected = Expected(oracle, format, valueOf(input), ref fromBinary128);
            var actual = format.Canonical(resultOf(input));
            if (actual == expected)
            {
                continue;
            }

            if (wrong == 0)
            {
                first = string.Create(CultureInfo.InvariantCulture, $"input 0x{input:X4}, expected 0x{expected:X4}, actual 0x{actual:X4}");
            }

            wrong++;
        }

        if (wrong != 0)
        {
            Assert.Fail(string.Create(
                CultureInfo.InvariantCulture,
                $"{name}: {wrong} wrong results, the first at {first} ({fromBinary128} expected values taken from binary128)."));
        }
    }

    // Every function here is exact or correctly rounded, so one expected bit pattern exists for each input.
    private static ushort Expected(Oracle oracle, SmallFormat format, double x, ref int fromBinary128)
    {
        if (oracle.Approximate is { } approximate)
        {
            var result = approximate(x);
            if (!IsNearBorder(format, result))
            {
                return format.Round(result);
            }
        }

        fromBinary128++;
        return format.Round(ToDoubleRoundedToOdd(oracle.Exact(x)));
    }

    // A zero is taken as it is: its neighbours have both signs, and System.Math gives it only where it is the result.
    private static bool IsNearBorder(SmallFormat format, double result)
    {
        if (result == 0.0)
        {
            return false;
        }

        var below = result;
        var above = result;
        for (var step = 0; step < UncertainUlps; step++)
        {
            below = Math.BitDecrement(below);
            above = Math.BitIncrement(above);
        }

        return format.Round(below) != format.Round(above);
    }

    // Rounding to odd here keeps the following rounding to 11 or 8 significand bits a single rounding of the binary128 value.
    private static double ToDoubleRoundedToOdd(__float128 value)
    {
        var nearest = (double)value;
        __float128 back = nearest;
        if (double.IsNaN(nearest) || back == value || (BitConverter.DoubleToInt64Bits(nearest) & 1) != 0)
        {
            return nearest;
        }

        return back < value ? Math.BitIncrement(nearest) : Math.BitDecrement(nearest);
    }

    // Approximate is a double computation within UncertainUlps of the true result; without one, binary128 gives every value.
    // The integral functions, sqrt, rsqrt and rcp take binary128 throughout: those under test use System.Math or double division.
    private static Oracle GetOracle(string name) => name switch
    {
        "ceil" => new(null, CudaCalls.__nv_fp128_ceil),
        "floor" => new(null, CudaCalls.__nv_fp128_floor),
        "rint" => new(null, CudaCalls.__nv_fp128_rint),
        "trunc" => new(null, CudaCalls.__nv_fp128_trunc),
        "exp" => new(Math.Exp, CudaCalls.__nv_fp128_exp),
        "exp2" => new(x => Math.Pow(2.0, x), CudaCalls.__nv_fp128_exp2),
        "exp10" => new(x => Math.Pow(10.0, x), CudaCalls.__nv_fp128_exp10),
        "log" => new(Math.Log, CudaCalls.__nv_fp128_log),
        "log2" => new(double.Log2, CudaCalls.__nv_fp128_log2),
        "log10" => new(Math.Log10, CudaCalls.__nv_fp128_log10),
        "sqrt" => new(null, CudaCalls.__nv_fp128_sqrt),
        "rsqrt" => new(null, x => CudaCalls.__nv_fp128_div(1.0, CudaCalls.__nv_fp128_sqrt(x))),
        "rcp" => new(null, x => CudaCalls.__nv_fp128_div(1.0, x)),
        "sin" => new(Math.Sin, CudaCalls.__nv_fp128_sin),
        "cos" => new(Math.Cos, CudaCalls.__nv_fp128_cos),
        "tanh" => new(Math.Tanh, CudaCalls.__nv_fp128_tanh),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown math function."),
    };

    private static Func<Half, Half> GetHalfFunction(string name) => name switch
    {
        "ceil" => CudaCalls.hceil,
        "floor" => CudaCalls.hfloor,
        "rint" => CudaCalls.hrint,
        "trunc" => CudaCalls.htrunc,
        "exp" => CudaCalls.hexp,
        "exp2" => CudaCalls.hexp2,
        "exp10" => CudaCalls.hexp10,
        "log" => CudaCalls.hlog,
        "log2" => CudaCalls.hlog2,
        "log10" => CudaCalls.hlog10,
        "sqrt" => CudaCalls.hsqrt,
        "rsqrt" => CudaCalls.hrsqrt,
        "rcp" => CudaCalls.hrcp,
        "sin" => CudaCalls.hsin,
        "cos" => CudaCalls.hcos,
        "tanh" => CudaCalls.htanh,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown half math function."),
    };

    private static Func<BFloat16, BFloat16> GetBFloat16Function(string name) => name switch
    {
        "ceil" => CudaCalls.hceil,
        "floor" => CudaCalls.hfloor,
        "rint" => CudaCalls.hrint,
        "trunc" => CudaCalls.htrunc,
        "exp" => CudaCalls.hexp,
        "exp2" => CudaCalls.hexp2,
        "exp10" => CudaCalls.hexp10,
        "log" => CudaCalls.hlog,
        "log2" => CudaCalls.hlog2,
        "log10" => CudaCalls.hlog10,
        "sqrt" => CudaCalls.hsqrt,
        "rsqrt" => CudaCalls.hrsqrt,
        "rcp" => CudaCalls.hrcp,
        "sin" => CudaCalls.hsin,
        "cos" => CudaCalls.hcos,
        "tanh" => CudaCalls.htanh,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown bfloat16 math function."),
    };

    private static Half HalfFrom(ushort bits) => BitConverter.UInt16BitsToHalf(bits);

    private static ushort HalfBits(Half value) => BitConverter.HalfToUInt16Bits(value);

    private static void AssertHalfEqual(Half expected, Half actual)
    {
        var expectedBits = Half.IsNaN(expected) ? HalfCanonicalNan : HalfBits(expected);
        var actualBits = Half.IsNaN(actual) ? HalfCanonicalNan : HalfBits(actual);
        Assert.Equal(expectedBits, actualBits);
    }

    private static void AssertBFloat16Equal(BFloat16 expected, BFloat16 actual)
    {
        var expectedBits = (expected.Bits & MagnitudeMask) > BFloat16Infinity ? BFloat16CanonicalNan : expected.Bits;
        var actualBits = (actual.Bits & MagnitudeMask) > BFloat16Infinity ? BFloat16CanonicalNan : actual.Bits;
        Assert.Equal(expectedBits, actualBits);
    }

    private static void AssertPairMatch(Half2 actual, Half expectedX, Half expectedY)
    {
        AssertHalfEqual(expectedX, actual.x);
        AssertHalfEqual(expectedY, actual.y);
    }

    private static void AssertPairMatch(BFloat16x2 actual, BFloat16 expectedX, BFloat16 expectedY)
    {
        AssertBFloat16Equal(expectedX, actual.x);
        AssertBFloat16Equal(expectedY, actual.y);
    }

    private sealed record Oracle(Func<double, double>? Approximate, Func<__float128, __float128> Exact);

    // A 16-bit binary format with one sign bit. NaN compares as CanonicalNan, as the functions promise no NaN bits.
    private sealed record SmallFormat(int FractionBits, int MinExponent, ushort Infinity, ushort CanonicalNan)
    {
        public ushort Canonical(ushort bits) => (bits & MagnitudeMask) > Infinity ? CanonicalNan : bits;

        // Rounds once to nearest, ties to even.
        public ushort Round(double value)
        {
            if (double.IsNaN(value))
            {
                return CanonicalNan;
            }

            var sign = double.IsNegative(value) ? MagnitudeMask + 1 : 0;
            var magnitude = Math.Abs(value);
            if (double.IsPositiveInfinity(magnitude))
            {
                return (ushort)(sign | Infinity);
            }

            var exponent = Math.Max(Math.ILogB(magnitude), MinExponent);
            var units = (long)Math.Round(Math.ScaleB(magnitude, FractionBits - exponent), MidpointRounding.ToEven);

            // The implicit bit of a normal value, and a carry out of the significand, add into the exponent field.
            var bits = ((long)(exponent - MinExponent) << FractionBits) + units;
            return (ushort)(sign | (int)Math.Min(bits, Infinity));
        }
    }
}
