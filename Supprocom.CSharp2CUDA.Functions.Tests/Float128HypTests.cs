using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Float128HypTests
{
    private const string PositiveZero = "00000000000000000000000000000000";
    private const string NegativeZero = "80000000000000000000000000000000";
    private const string PositiveInfinity = "7fff0000000000000000000000000000";
    private const string NegativeInfinity = "ffff0000000000000000000000000000";
    private const string QuietNan = "7fff8000000000000000000000000000";
    private const string One = "3fff0000000000000000000000000000";
    private const string NegativeOne = "bfff0000000000000000000000000000";
    private const string Three = "40008000000000000000000000000000";
    private const string NegativeThree = "c0008000000000000000000000000000";

    [Fact]
    public void HyperbolicFunctionsMatchTableRows()
    {
        // H1: sinh(1)
        AssertBits("3fff2cd9fc44eb9825a80249487f0650", CudaCalls.__nv_fp128_sinh(Q(One)));

        // H2: sinh(2^-50)
        AssertBits("3fcd00000000000000000000000002ab", CudaCalls.__nv_fp128_sinh(Q("3fcd0000000000000000000000000000")));

        // H3: sinh(3fc15555555555555555555555555555)
        AssertBits("3fc15555555555555555555555555555", CudaCalls.__nv_fp128_sinh(Q("3fc15555555555555555555555555555")));

        // H4: cosh(11357)
        AssertBits("7ffe9c4ee6ccd99198cfae8ca4db64a7", CudaCalls.__nv_fp128_cosh(Q("400c62e8000000000000000000000000")));

        // H5: sinh(11357)
        AssertBits("7ffe9c4ee6ccd99198cfae8ca4db64a7", CudaCalls.__nv_fp128_sinh(Q("400c62e8000000000000000000000000")));

        // H6: tanh(100); tanh(-100)
        AssertBits(One, CudaCalls.__nv_fp128_tanh(Q("40059000000000000000000000000000")));
        AssertBits(NegativeOne, CudaCalls.__nv_fp128_tanh(Q("c0059000000000000000000000000000")));

        // H7: tanh(1)
        AssertBits("3ffe85efab514f394558632be293c427", CudaCalls.__nv_fp128_tanh(Q(One)));
    }

    [Fact]
    public void InverseHyperbolicAndHypotMatchTableRows()
    {
        // H8: asinh(-2^-80)
        AssertBits("bfaf0000000000000000000000000000", CudaCalls.__nv_fp128_asinh(Q("bfaf0000000000000000000000000000")));

        // H9: asinh(2^10000)
        AssertBits("400bb142a3a586b8a50402a187b15b24", CudaCalls.__nv_fp128_asinh(Q("670f0000000000000000000000000000")));

        // H10: acosh(1 + 2^-112)
        AssertBits("3fc76a09e667f3bcc908b2fb1366ea95", CudaCalls.__nv_fp128_acosh(Q("3fff0000000000000000000000000001")));

        // H11: atanh(1 - 2^-113)
        AssertBits("40043c133ab16db990b9ff9d97e6c709", CudaCalls.__nv_fp128_atanh(Q("3ffeffffffffffffffffffffffffffff")));

        // H12: atanh(-1); atanh(1 + 2^-112)
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_atanh(Q(NegativeOne)));
        AssertNaN(CudaCalls.__nv_fp128_atanh(Q("3fff0000000000000000000000000001")));

        // H13: hypot(-3, -0)
        AssertBits(Three, CudaCalls.__nv_fp128_hypot(Q(NegativeThree), Q(NegativeZero)));

        // H14: hypot(2^16000, 2^16000)
        AssertBits(
            "7e7f6a09e667f3bcc908b2fb1366ea95",
            CudaCalls.__nv_fp128_hypot(Q("7e7f0000000000000000000000000000"), Q("7e7f0000000000000000000000000000")));

        // H15: hypot(0x...03, 0x...04)
        AssertBits(
            "00000000000000000000000000000005",
            CudaCalls.__nv_fp128_hypot(Q("00000000000000000000000000000003"), Q("00000000000000000000000000000004")));

        // H16: hypot(1, 3fc70000000000000010000000000000)
        AssertBits(
            "3fff0000000000000000000000000001",
            CudaCalls.__nv_fp128_hypot(Q(One), Q("3fc70000000000000010000000000000")));

        // H17: hypot(-inf, NaN)
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_hypot(Q(NegativeInfinity), Q(QuietNan)));
    }

    [Fact]
    public void HyperbolicAndHypotSpecialValuesMatchSpecification()
    {
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_sinh(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_sinh(Q(NegativeZero)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_sinh(Q(PositiveInfinity)));
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_sinh(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_sinh(Q(QuietNan)));

        AssertBits(One, CudaCalls.__nv_fp128_cosh(Q(PositiveZero)));
        AssertBits(One, CudaCalls.__nv_fp128_cosh(Q(NegativeZero)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_cosh(Q(PositiveInfinity)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_cosh(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_cosh(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_tanh(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_tanh(Q(NegativeZero)));
        AssertBits(One, CudaCalls.__nv_fp128_tanh(Q(PositiveInfinity)));
        AssertBits(NegativeOne, CudaCalls.__nv_fp128_tanh(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_tanh(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_asinh(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_asinh(Q(NegativeZero)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_asinh(Q(PositiveInfinity)));
        AssertBits(NegativeInfinity, CudaCalls.__nv_fp128_asinh(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_asinh(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_acosh(Q(One)));
        AssertNaN(CudaCalls.__nv_fp128_acosh(Q(PositiveZero)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_acosh(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_acosh(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_acosh(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_atanh(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_atanh(Q(NegativeZero)));
        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_atanh(Q(One)));
        AssertNaN(CudaCalls.__nv_fp128_atanh(Q(QuietNan)));

        AssertBits(PositiveInfinity, CudaCalls.__nv_fp128_hypot(Q(QuietNan), Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_hypot(Q(QuietNan), Q(One)));
        AssertBits(Three, CudaCalls.__nv_fp128_hypot(Q(PositiveZero), Q(NegativeThree)));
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
