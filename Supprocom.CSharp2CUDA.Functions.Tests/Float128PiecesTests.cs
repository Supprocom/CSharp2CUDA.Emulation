using System.Globalization;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Float128PiecesTests
{
    private const string PosZeroHex = "00000000000000000000000000000000";
    private const string NegZeroHex = "80000000000000000000000000000000";
    private const string OneHex = "3fff0000000000000000000000000000";
    private const string PosInfHex = "7fff0000000000000000000000000000";
    private const string NegInfHex = "ffff0000000000000000000000000000";
    private const string QuietNanHex = "7fff8000000000000000000000000000";

    private static readonly UInt128 SignMask = UInt128.One << 127;
    private static readonly UInt128 MagnitudeMask = SignMask - UInt128.One;
    private static readonly UInt128 InfBits = (UInt128)0x7fff << 112;

    [Fact]
    public void P01FmodLargeExponentGap() =>
        AssertBits(OneHex, __nv_fp128_fmod(FromHex("40c70000000000000000000000000000"), 3));

    [Fact]
    public void P02FmodNegativeExactDivisibleKeepsSign() =>
        AssertBits(NegZeroHex, __nv_fp128_fmod(-6, 3));

    [Fact]
    public void P03RemainderTieToEvenLow() =>
        AssertBits(OneHex, __nv_fp128_remainder(5, 2));

    [Fact]
    public void P04RemainderTieToEvenHigh() =>
        AssertBits("bfff0000000000000000000000000000", __nv_fp128_remainder(7, 2));

    [Fact]
    public void P05FmodFullQuadPrecision() =>
        AssertBits(
            "3ffb9999999999999999999999999996",
            __nv_fp128_fmod(1, FromHex("3ffb999999999999999999999999999a")));

    [Fact]
    public void P06RintTieToEven() =>
        AssertBits("40000000000000000000000000000000", __nv_fp128_rint(2.5));

    [Fact]
    public void P07RoundTieAwayFromZero() =>
        AssertBits("40008000000000000000000000000000", __nv_fp128_round(2.5));

    [Fact]
    public void P08RintHugeHalfInteger() =>
        AssertBits(
            "406f0000000000000000000000000000",
            __nv_fp128_rint(FromHex("406effffffffffffffffffffffffffff")));

    [Fact]
    public void P09CeilNegativeHalfKeepsSign() =>
        AssertBits(NegZeroHex, __nv_fp128_ceil(-0.5));

    [Fact]
    public void P10FloorNegativeSmallestSubnormal() =>
        AssertBits(
            "bfff0000000000000000000000000000",
            __nv_fp128_floor(FromHex("80000000000000000000000000000001")));

    [Fact]
    public void P11FmaxNanAndFminSignedZeros()
    {
        var nan = FromHex(QuietNanHex);
        var negZero = FromHex(NegZeroHex);
        var posZero = FromHex(PosZeroHex);
        AssertBits(OneHex, __nv_fp128_fmax(nan, 1));
        AssertBits(NegZeroHex, __nv_fp128_fmin(negZero, posZero));
        AssertBits(NegZeroHex, __nv_fp128_fmin(posZero, negZero));
    }

    [Fact]
    public void P12FdimPropagatesNan() =>
        Assert.True(IsNan(__nv_fp128_fdim(1, FromHex(QuietNanHex)).ToBits()));

    [Fact]
    public void P13FrexpNormalizesSubnormal()
    {
        var frac = __nv_fp128_frexp(FromHex("00000000000000000000000000000001"), out var exp);
        AssertBits("3ffe0000000000000000000000000000", frac);
        Assert.Equal(-16493, exp);
    }

    [Fact]
    public void P14LdexpSingleRoundingFromMaxToMinSubnormal() =>
        AssertBits(
            "00000000000000000000000000000001",
            __nv_fp128_ldexp(FromHex("7ffeffffffffffffffffffffffffffff"), -32878));

    [Fact]
    public void P15LdexpRoundsTieIntoSmallestSubnormal() =>
        AssertBits(
            "00000000000000000000000000000001",
            __nv_fp128_ldexp(FromHex("3fff0000000000000000000000000001"), -16495));

    [Fact]
    public void P16LdexpExtremeIntExponents()
    {
        AssertBits(PosInfHex, __nv_fp128_ldexp(1, int.MaxValue));
        AssertBits(PosZeroHex, __nv_fp128_ldexp(1, int.MinValue));
    }

    [Fact]
    public void P17ModfNegativeFractionalValue()
    {
        var frac = __nv_fp128_modf(-2.5, out var whole);
        AssertBits("bffe0000000000000000000000000000", frac);
        AssertBits("c0000000000000000000000000000000", whole);
    }

    [Fact]
    public void P18ModfNegativeInfinity()
    {
        var frac = __nv_fp128_modf(FromHex(NegInfHex), out var whole);
        AssertBits(NegZeroHex, frac);
        AssertBits(NegInfHex, whole);
    }

    [Fact]
    public void P19IlogbSubnormalZeroAndInfinity()
    {
        Assert.Equal(-16494, __nv_fp128_ilogb(FromHex("00000000000000000000000000000001")));
        Assert.Equal(int.MinValue, __nv_fp128_ilogb(0));
        Assert.Equal(int.MinValue, __nv_fp128_ilogb(FromHex(QuietNanHex)));
        Assert.Equal(int.MaxValue, __nv_fp128_ilogb(FromHex(PosInfHex)));
    }

    [Fact]
    public void P20CopysignSetsSignBitOnNan()
    {
        var result = __nv_fp128_copysign(FromHex(QuietNanHex), -1);
        Assert.NotEqual(UInt128.Zero, result.ToBits() & SignMask);
    }

    [Fact]
    public void P21FabsClearsNegativeZeroSign() =>
        AssertBits(PosZeroHex, __nv_fp128_fabs(FromHex(NegZeroHex)));

    [Fact]
    public void P22TruncMatchesTowardZeroAndSignedZero()
    {
        AssertBits("c0000000000000000000000000000000", __nv_fp128_trunc(FromHex("c0004000000000000000000000000000")));
        AssertBits(NegZeroHex, __nv_fp128_trunc(FromHex("bffe0000000000000000000000000000")));
    }

    [Fact]
    public void P23IsnanDistinguishesNanFromInfinity()
    {
        Assert.Equal(1, __nv_fp128_isnan(FromHex(QuietNanHex)));
        Assert.Equal(0, __nv_fp128_isnan(FromHex(PosInfHex)));
    }

    [Fact]
    public void P24IsunorderedChecksBothOperands()
    {
        Assert.Equal(1, __nv_fp128_isunordered(1, FromHex(QuietNanHex)));
        Assert.Equal(0, __nv_fp128_isunordered(1, 2));
    }

    [Fact]
    public void P25FmaxSignedZerosAlwaysPositive()
    {
        var negZero = FromHex(NegZeroHex);
        var posZero = FromHex(PosZeroHex);
        AssertBits(PosZeroHex, __nv_fp128_fmax(negZero, posZero));
        AssertBits(PosZeroHex, __nv_fp128_fmax(posZero, negZero));
    }

    [Fact]
    public void FrexpStoresZeroForInfAndNan()
    {
        var posInf = FromHex(PosInfHex);
        var nan = FromHex(QuietNanHex);
        AssertBits(PosInfHex, __nv_fp128_frexp(posInf, out var infExp));
        Assert.Equal(0, infExp);
        Assert.True(IsNan(__nv_fp128_frexp(nan, out var nanExp).ToBits()));
        Assert.Equal(0, nanExp);
    }

    [Fact]
    public void GeneratedFmodAndRemainderMatchReference()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "Data", "fp128_exact.txt");
        var count = 0;
        foreach (var line in File.ReadLines(path))
        {
            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            var op = parts[0];
            if (op is not ("fmod" or "remainder"))
            {
                continue;
            }

            var x = FromHex(parts[1]);
            var y = FromHex(parts[2]);
            var actual = string.Equals(op, "fmod", StringComparison.Ordinal) ? __nv_fp128_fmod(x, y) : __nv_fp128_remainder(x, y);
            AssertSameBits(ParseHex(parts[3]), actual.ToBits(), op, line);
            count++;
        }

        Assert.Equal(1000, count);
    }

    private static bool IsNan(UInt128 bits) => (bits & MagnitudeMask) > InfBits;

    private static UInt128 ParseHex(string hex) =>
        UInt128.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture);

    private static __float128 FromHex(string hex) => __float128.FromBits(ParseHex(hex));

    private static void AssertBits(string expectedHex, __float128 actual) =>
        Assert.Equal(
            ParseHex(expectedHex).ToString("x32", CultureInfo.InvariantCulture),
            actual.ToBits().ToString("x32", CultureInfo.InvariantCulture));

    private static void AssertSameBits(UInt128 expected, UInt128 actual, string op, string line)
    {
        if (IsNan(expected))
        {
            Assert.True(IsNan(actual), $"{op}: expected NaN for '{line}', got 0x{actual.ToString("x32", CultureInfo.InvariantCulture)}");
            return;
        }

        if (expected != actual)
        {
            Assert.Fail($"{op}: '{line}' got 0x{actual.ToString("x32", CultureInfo.InvariantCulture)}");
        }
    }
}
