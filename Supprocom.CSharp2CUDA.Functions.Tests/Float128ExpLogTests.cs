using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Float128ExpLogTests
{
    private const string PositiveZero = "00000000000000000000000000000000";
    private const string NegativeZero = "80000000000000000000000000000000";
    private const string PositiveInfinity = "7fff0000000000000000000000000000";
    private const string NegativeInfinity = "ffff0000000000000000000000000000";
    private const string QuietNan = "7fff8000000000000000000000000000";
    private const string One = "3fff0000000000000000000000000000";
    private const string NegativeOne = "bfff0000000000000000000000000000";
    private const string Two = "40000000000000000000000000000000";
    private const string Three = "40008000000000000000000000000000";
    private const string NegativeTwo = "c0000000000000000000000000000000";
    private const string NegativeThree = "c0008000000000000000000000000000";
    private const string Half = "3ffe0000000000000000000000000000";

    [Theory]
    [InlineData(One, "40005bf0a8b1457695355fb8ac404e7a")] // L1: exp(1)
    [InlineData("400c62e0000000000000000000000000", "7ffe2f5c036bda9471f881247e0e3df7")] // L2: exp(11356)
    [InlineData("400c62e8000000000000000000000000", PositiveInfinity)] // L3: exp(11357)
    [InlineData("c00c6548000000000000000000000000", "00000000000000000000000000000001")] // L4: exp(-11433)
    public void ExpMatchesTableRows(string input, string expected) =>
        AssertBits(expected, CudaCalls.__nv_fp128_exp(Q(input)));

    [Fact]
    public void Expm1Exp2Exp10MatchTableRows()
    {
        // L5: expm1(2^-100)
        AssertBits("3f9b0000000000000000000000000800", CudaCalls.__nv_fp128_expm1(Q("3f9b0000000000000000000000000000")));

        // L6: exp2(-16494); exp2(-16495)
        AssertBits("00000000000000000000000000000001", CudaCalls.__nv_fp128_exp2(Q("c00d01b8000000000000000000000000")));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_exp2(Q("c00d01bc000000000000000000000000")));

        // L7: exp10(48)
        AssertBits("409e5e531a0a1c872bad2ce16256fe82", CudaCalls.__nv_fp128_exp10(Q("40048000000000000000000000000000")));
    }

    [Fact]
    public void LogFunctionsMatchTableRows()
    {
        // L8: log(1 + 2^-112)
        AssertBits("3f8effffffffffffffffffffffffffff", CudaCalls.__nv_fp128_log(Q("3fff0000000000000000000000000001")));

        // L9: log(0x...01)
        AssertBits("c00c6546282207802c89d24d65e96274", CudaCalls.__nv_fp128_log(Q("00000000000000000000000000000001")));

        // L10: log2(2^-16494)
        AssertBits("c00d01b8000000000000000000000000", CudaCalls.__nv_fp128_log2(Q("00000000000000000000000000000001")));

        // L11: log10(2)
        AssertBits("3ffd34413509f79fef311f12b35816f9", CudaCalls.__nv_fp128_log10(Q(Two)));

        // L12: log1p(2^-100)
        AssertBits("3f9afffffffffffffffffffffffff000", CudaCalls.__nv_fp128_log1p(Q("3f9b0000000000000000000000000000")));
    }

    [Fact]
    public void PowMatchesTableRows()
    {
        // L13: pow(1 + 2^-100, 2^100)
        AssertBits(
            "40005bf0a8b1457695355fb8ac40439b",
            CudaCalls.__nv_fp128_pow(Q("3fff0000000000000000000000001000"), Q("40630000000000000000000000000000")));

        // L14: pow(2, 0.5)
        AssertBits("3fff6a09e667f3bcc908b2fb1366ea95", CudaCalls.__nv_fp128_pow(Q(Two), Q(Half)));

        // L15: pow(-8, 3); pow(-8, 1/3 rounded to binary128)
        AssertBits("c0080000000000000000000000000000", CudaCalls.__nv_fp128_pow(Q("c0020000000000000000000000000000"), Q(Three)));
        AssertNaN(CudaCalls.__nv_fp128_pow(Q("c0020000000000000000000000000000"), Q("3ffd5555555555555555555555555555")));

        // L16: pow(-0, -3); pow(-0, -2); pow(-0, 3)
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_pow(Q(NegativeZero), Q(NegativeThree)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_pow(Q(NegativeZero), Q(NegativeTwo)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_pow(Q(NegativeZero), Q(Three)));

        // L17: pow(NaN, 0); pow(1, NaN); pow(-1, -inf)
        AssertBits(One, CudaCalls.__nv_fp128_pow(Q(QuietNan), Q(PositiveZero)));
        AssertBits(One, CudaCalls.__nv_fp128_pow(Q(One), Q(QuietNan)));
        AssertBits(One, CudaCalls.__nv_fp128_pow(Q(NegativeOne), Q(NegativeInfinity)));

        // L18: pow(-2, 2^112 + 1)
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_pow(Q(NegativeTwo), Q("406f0000000000000000000000000001")));

        // L19: pow(3, 40)
        AssertBits("403e517168a4523fd042000000000000", CudaCalls.__nv_fp128_pow(Q(Three), Q("40044000000000000000000000000000")));
    }

    [Fact]
    public void ExpAndLogSpecialValuesMatchSpecification()
    {
        AssertBits(One, CudaCalls.__nv_fp128_exp(Q(PositiveZero)));
        AssertBits(One, CudaCalls.__nv_fp128_exp(Q(NegativeZero)));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_exp(Q(NegativeInfinity)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_exp(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_exp(Q(QuietNan)));

        AssertBits(One, CudaCalls.__nv_fp128_exp2(Q(NegativeZero)));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_exp2(Q(NegativeInfinity)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_exp2(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_exp2(Q(QuietNan)));

        AssertBits(One, CudaCalls.__nv_fp128_exp10(Q(NegativeZero)));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_exp10(Q(NegativeInfinity)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_exp10(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_exp10(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_expm1(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_expm1(Q(NegativeZero)));
        AssertBits(NegativeOne, CudaCalls.__nv_fp128_expm1(Q(NegativeInfinity)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_expm1(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_expm1(Q(QuietNan)));

        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_log(Q(PositiveZero)));
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_log(Q(NegativeZero)));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_log(Q(One)));
        AssertNaN(CudaCalls.__nv_fp128_log(Q(NegativeOne)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_log(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_log(Q(QuietNan)));

        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_log2(Q(NegativeZero)));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_log2(Q(One)));
        AssertNaN(CudaCalls.__nv_fp128_log2(Q(NegativeOne)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_log2(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_log2(Q(QuietNan)));

        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_log10(Q(NegativeZero)));
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_log10(Q(One)));
        AssertNaN(CudaCalls.__nv_fp128_log10(Q(NegativeOne)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_log10(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_log10(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_log1p(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_log1p(Q(NegativeZero)));
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_log1p(Q(NegativeOne)));
        AssertNaN(CudaCalls.__nv_fp128_log1p(Q(NegativeTwo)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_log1p(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_log1p(Q(QuietNan)));
    }

    private static __float128 Q(string hex) =>
        __float128.FromBits(UInt128.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture));

    private static void AssertBits(string expectedHex, __float128 actual) =>
        Assert.Equal(expectedHex, actual.ToBits().ToString("x32", CultureInfo.InvariantCulture));

    private static void AssertNaN(__float128 actual)
    {
        var magnitude = actual.ToBits() & ~(UInt128.One << 127);
        Assert.True(magnitude > ((UInt128)0x7FFF << 112));
    }
}
