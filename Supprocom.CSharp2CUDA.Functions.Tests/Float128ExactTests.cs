using System.Globalization;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Float128ExactTests
{
    private static readonly UInt128 SignMask = UInt128.One << 127;
    private static readonly UInt128 MagnitudeMask = SignMask - UInt128.One;
    private static readonly UInt128 InfBits = (UInt128)0x7fff << 112;

    [Fact]
    public void E01FmaCatastrophicCancellation() =>
        AssertBits(
            "bf8d0000000000000000000000000000",
            __nv_fp128_fma(
                FromHex("3fff0000000000000080000000000000"),
                FromHex("3ffeffffffffffffff00000000000000"),
                FromHex("bfff0000000000000000000000000000")));

    [Fact]
    public void E02AddKeepsFarStickyBit() =>
        AssertBits(
            "3fff0000000000000000000000000001",
            __nv_fp128_add(
                FromHex("3fff0000000000000000000000000000"),
                FromHex("3f8e0000000000000000000002000000")));

    [Fact]
    public void E03AddTieToEvenDown() =>
        AssertBits(
            "3fff0000000000000000000000000000",
            __nv_fp128_add(1, FromHex("3f8e0000000000000000000000000000")));

    [Fact]
    public void E04AddTieToEvenUp() =>
        AssertBits(
            "3fff0000000000000000000000000002",
            __nv_fp128_add(
                FromHex("3fff0000000000000000000000000001"),
                FromHex("3f8e0000000000000000000000000000")));

    [Fact]
    public void E05AddTieAtMaxOverflowsToInfinity() =>
        AssertBits(
            "7fff0000000000000000000000000000",
            __nv_fp128_add(
                FromHex("7ffeffffffffffffffffffffffffffff"),
                FromHex("7f8d0000000000000000000000000000")));

    [Fact]
    public void E06AddBelowTieAtMaxStaysFinite() =>
        AssertBits(
            "7ffeffffffffffffffffffffffffffff",
            __nv_fp128_add(
                FromHex("7ffeffffffffffffffffffffffffffff"),
                FromHex("7f8c0000000000000000000000000000")));

    [Fact]
    public void E07MulSmallestSubnormalByHalfRoundsToZero() =>
        AssertBits(
            "00000000000000000000000000000000",
            __nv_fp128_mul(FromHex("00000000000000000000000000000001"), 0.5));

    [Fact]
    public void E08MulSubnormalTieToEvenUp() =>
        AssertBits(
            "00000000000000000000000000000002",
            __nv_fp128_mul(FromHex("00000000000000000000000000000003"), 0.5));

    [Fact]
    public void E09MulKeepsSubnormalResult() =>
        AssertBits(
            "00008000000000000000000000000000",
            __nv_fp128_mul(FromHex("00010000000000000000000000000001"), 0.5));

    [Fact]
    public void E10AddNegativeZeroAndPositiveZero() =>
        AssertBits(
            "00000000000000000000000000000000",
            __nv_fp128_add(FromHex("80000000000000000000000000000000"), 0));

    [Fact]
    public void E11FmaNegativeZeroResult() =>
        AssertBits(
            "80000000000000000000000000000000",
            __nv_fp128_fma(
                FromHex("80000000000000000000000000000000"),
                1,
                FromHex("80000000000000000000000000000000")));

    [Fact]
    public void E12DivOneByThree() =>
        AssertBits("3ffd5555555555555555555555555555", __nv_fp128_div(1, 3));

    [Fact]
    public void E13DivOneByNegativeZero() =>
        AssertBits(
            "ffff0000000000000000000000000000",
            __nv_fp128_div(1, FromHex("80000000000000000000000000000000")));

    [Fact]
    public void E14SqrtTwo() =>
        AssertBits("3fff6a09e667f3bcc908b2fb1366ea95", __nv_fp128_sqrt(2));

    [Fact]
    public void E15SqrtSmallestSubnormal() =>
        AssertBits(
            "1fc80000000000000000000000000000",
            __nv_fp128_sqrt(FromHex("00000000000000000000000000000001")));

    [Fact]
    public void E16FmaAvoidsIntermediateProductOverflow() =>
        AssertBits(
            "7ffeffffffffffffffffffffffffffff",
            __nv_fp128_fma(
                FromHex("7ffeffffffffffffffffffffffffffff"),
                2,
                FromHex("fffeffffffffffffffffffffffffffff")));

    [Fact]
    public void SpecialValuesMatchIeeeRules()
    {
        var posZero = FromHex("00000000000000000000000000000000");
        var negZero = FromHex("80000000000000000000000000000000");
        var posInf = FromHex("7fff0000000000000000000000000000");
        var negInf = FromHex("ffff0000000000000000000000000000");
        Assert.True(IsNan(__nv_fp128_div(posZero, posZero).ToBits()));
        Assert.True(IsNan(__nv_fp128_div(posInf, negInf).ToBits()));
        Assert.True(IsNan(__nv_fp128_mul(posZero, posInf).ToBits()));
        Assert.True(IsNan(__nv_fp128_sub(posInf, posInf).ToBits()));
        Assert.True(IsNan(__nv_fp128_sqrt(-1).ToBits()));
        Assert.Equal(negZero.ToBits(), __nv_fp128_sqrt(negZero).ToBits());
        Assert.Equal(posZero.ToBits(), __nv_fp128_add(1, -1).ToBits());
    }

    [Fact]
    public void GeneratedExactOperationsMatchReference()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "Data", "fp128_exact.txt");
        var count = 0;
        foreach (var line in File.ReadLines(path))
        {
            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            var op = parts[0];
            if (op is "fmod" or "remainder")
            {
                continue;
            }

            var actual = EvaluateExact(op, parts);
            var expected = ParseHex(parts[^1]);
            AssertSameBits(expected, actual.ToBits(), op, line);
            count++;
        }

        Assert.Equal(12000, count);
    }

    private static __float128 EvaluateExact(string op, string[] parts) =>
        op switch
        {
            "add" => __nv_fp128_add(FromHex(parts[1]), FromHex(parts[2])),
            "sub" => __nv_fp128_sub(FromHex(parts[1]), FromHex(parts[2])),
            "mul" => __nv_fp128_mul(FromHex(parts[1]), FromHex(parts[2])),
            "div" => __nv_fp128_div(FromHex(parts[1]), FromHex(parts[2])),
            "sqrt" => __nv_fp128_sqrt(FromHex(parts[1])),
            "fma" => __nv_fp128_fma(FromHex(parts[1]), FromHex(parts[2]), FromHex(parts[3])),
            _ => throw new InvalidOperationException($"Unexpected operation: {op}"),
        };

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
