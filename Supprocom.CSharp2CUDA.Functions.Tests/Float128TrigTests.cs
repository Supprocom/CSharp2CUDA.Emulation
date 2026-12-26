using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class Float128TrigTests
{
    private const string PositiveZero = "00000000000000000000000000000000";
    private const string NegativeZero = "80000000000000000000000000000000";
    private const string PositiveInfinity = "7fff0000000000000000000000000000";
    private const string NegativeInfinity = "ffff0000000000000000000000000000";
    private const string QuietNan = "7fff8000000000000000000000000000";
    private const string One = "3fff0000000000000000000000000000";
    private const string NegativeOne = "bfff0000000000000000000000000000";
    private const string MaxValue = "7ffeffffffffffffffffffffffffffff";
    private const string PiQuad = "4000921fb54442d18469898cc51701b8";
    private const string HalfPiQuad = "3fff921fb54442d18469898cc51701b8";
    private const string NegHalfPiQuad = "bfff921fb54442d18469898cc51701b8";

    [Theory]
    [InlineData(One, "3ffeaed548f090cee0418dd3d2138a1e")] // G1: sin(1)
    [InlineData(PiQuad, "3f8dcd129024e088a67cc74020bbea64")] // G2: sin(pi rounded to quad)
    [InlineData("4000921fb54442d18000000000000000", "3fca1a62633145c06e0e689481270437")] // G3: sin(pi rounded to double)
    [InlineData("7e7f0000000000000000000000000000", "3ffe66038e67e2d1c49b6c6aabf7598c")] // G5: sin(2^16000)
    [InlineData(MaxValue, "3ffee761623db0b6ffc87a2204a2b017")] // G7: sin(largest)
    [InlineData("00000000000000000000000000000001", "00000000000000000000000000000001")] // G10a: sin(0x...01)
    [InlineData("80000000000000000000000000000001", "80000000000000000000000000000001")] // G10b: sin(0x80...01)
    public void SinMatchesTableRows(string input, string expected) =>
        AssertBits(expected, CudaCalls.__nv_fp128_sin(Q(input)));

    [Theory]
    [InlineData("4083d6329f1c35ca4bfabb9f56100000", "bffea4cfee7ab7f71019d8407a77211c")] // G4: cos(1e40)
    [InlineData("7e7f0000000000000000000000000000", "3ffe6e04ea2a311ebc0c66ac71142fcc")] // G6: cos(2^16000)
    public void CosMatchesTableRows(string input, string expected) =>
        AssertBits(expected, CudaCalls.__nv_fp128_cos(Q(input)));

    [Theory]
    [InlineData(PiQuad, "bf8dcd129024e088a67cc74020bbea64")] // G8: tan(pi rounded to quad)
    [InlineData(HalfPiQuad, "40711c46bd57277993a2ee60193c957b")] // G9: tan(pi/2 rounded to quad)
    [InlineData(NegativeZero, NegativeZero)] // G17b: tan(-0)
    public void TanMatchesTableRows(string input, string expected) =>
        AssertBits(expected, CudaCalls.__nv_fp128_tan(Q(input)));

    [Fact]
    public void InverseTrigMatchesTableRows()
    {
        // G11: asin(1 - 2^-113)
        AssertBits("3fff921fb54442d18369898cc51701b8", CudaCalls.__nv_fp128_asin(Q("3ffeffffffffffffffffffffffffffff")));

        // G12: acos(1 - 2^-113)
        AssertBits("3fc70000000000000000000000000000", CudaCalls.__nv_fp128_acos(Q("3ffeffffffffffffffffffffffffffff")));

        // G13: acos(-1)
        AssertBits(PiQuad, CudaCalls.__nv_fp128_acos(Q(NegativeOne)));

        // G14: atan(1)
        AssertBits("3ffe921fb54442d18469898cc51701b8", CudaCalls.__nv_fp128_atan(Q(One)));

        // G15: atan(2^-50)
        AssertBits("3fccfffffffffffffffffffffffff555", CudaCalls.__nv_fp128_atan(Q("3fcd0000000000000000000000000000")));

        // G16: atan(largest); atan(-inf)
        AssertBits(HalfPiQuad, CudaCalls.__nv_fp128_atan(Q(MaxValue)));
        AssertBits(NegHalfPiQuad, CudaCalls.__nv_fp128_atan(Q(NegativeInfinity)));

        // G17a: asin(-0)
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_asin(Q(NegativeZero)));

        // G18: acos(1 + 2^-112); cos(+inf)
        AssertNaN(CudaCalls.__nv_fp128_acos(Q("3fff0000000000000000000000000001")));
        AssertNaN(CudaCalls.__nv_fp128_cos(Q(PositiveInfinity)));
    }

    [Fact]
    public void TrigSpecialValuesMatchSpecification()
    {
        AssertBits(PositiveZero, CudaCalls.__nv_fp128_sin(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_sin(Q(NegativeZero)));
        AssertNaN(CudaCalls.__nv_fp128_sin(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_sin(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_sin(Q(QuietNan)));

        AssertBits(One, CudaCalls.__nv_fp128_cos(Q(PositiveZero)));
        AssertBits(One, CudaCalls.__nv_fp128_cos(Q(NegativeZero)));
        AssertNaN(CudaCalls.__nv_fp128_cos(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_cos(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_tan(Q(PositiveZero)));
        AssertNaN(CudaCalls.__nv_fp128_tan(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_tan(Q(NegativeInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_tan(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_asin(Q(PositiveZero)));
        AssertBits(HalfPiQuad, CudaCalls.__nv_fp128_asin(Q(One)));
        AssertBits(NegHalfPiQuad, CudaCalls.__nv_fp128_asin(Q(NegativeOne)));
        AssertNaN(CudaCalls.__nv_fp128_asin(Q("3fff0000000000000000000000000001")));
        AssertNaN(CudaCalls.__nv_fp128_asin(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_acos(Q(One)));
        AssertBits(HalfPiQuad, CudaCalls.__nv_fp128_acos(Q(PositiveZero)));
        AssertNaN(CudaCalls.__nv_fp128_acos(Q("bfff0000000000000000000000000001")));
        AssertNaN(CudaCalls.__nv_fp128_acos(Q(QuietNan)));

        AssertBits(PositiveZero, CudaCalls.__nv_fp128_atan(Q(PositiveZero)));
        AssertBits(NegativeZero, CudaCalls.__nv_fp128_atan(Q(NegativeZero)));
        AssertBits(HalfPiQuad, CudaCalls.__nv_fp128_atan(Q(PositiveInfinity)));
        AssertNaN(CudaCalls.__nv_fp128_atan(Q(QuietNan)));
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
