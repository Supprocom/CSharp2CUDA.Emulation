using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class StdComplexTests
{
    public static TheoryData<Type, int, int, string> LayoutCases() =>
        new()
        {
            { typeof(CudaComplexFloat), 8, 8, "cuda::std::complex<float>" },
            { typeof(CudaComplexDouble), 16, 16, "cuda::std::complex<double>" },
            { typeof(CudaComplexHalf), 4, 4, "cuda::std::complex<__half>" },
            { typeof(CudaComplexBFloat16), 4, 4, "cuda::std::complex<__nv_bfloat16>" },
        };

    [Theory]
    [MemberData(nameof(LayoutCases))]
    public void LayoutAlignmentAndCudaNameMatchLibcuPlusPlus(Type type, int size, int alignment, string cudaName)
    {
        var measure = typeof(StdComplexTests)
            .GetMethod(nameof(Measure), BindingFlags.NonPublic | BindingFlags.Static)!
            .MakeGenericMethod(type);
        var (actualSize, offset, probeSize) = ((int, int, int))measure.Invoke(null, null)!;

        Assert.Equal(size, actualSize);
        Assert.Equal(alignment, offset);
        Assert.Equal((alignment + size + alignment - 1) / alignment * alignment, probeSize);
        Assert.Equal(cudaName, type.GetCustomAttribute<CudaNameAttribute>()!.Name);
    }

    [Fact]
    public void PartsAreContiguousRealThenImag()
    {
        var cf = new CudaComplexFloat(1.25f, -2.5f);
        var cd = new CudaComplexDouble(3.5, -4.25);
        var ch = new CudaComplexHalf((Half)1.5f, (Half)(-2.0f));
        var cb = new CudaComplexBFloat16((BFloat16)3.0f, (BFloat16)(-4.0f));

        Assert.Equal(1.25f, MemoryMarshal.Cast<CudaComplexFloat, float>(MemoryMarshal.CreateSpan(ref cf, 1))[0]);
        Assert.Equal(-2.5f, MemoryMarshal.Cast<CudaComplexFloat, float>(MemoryMarshal.CreateSpan(ref cf, 1))[1]);
        Assert.Equal(3.5, MemoryMarshal.Cast<CudaComplexDouble, double>(MemoryMarshal.CreateSpan(ref cd, 1))[0]);
        Assert.Equal(-4.25, MemoryMarshal.Cast<CudaComplexDouble, double>(MemoryMarshal.CreateSpan(ref cd, 1))[1]);
        Assert.Equal((Half)1.5f, MemoryMarshal.Cast<CudaComplexHalf, Half>(MemoryMarshal.CreateSpan(ref ch, 1))[0]);
        Assert.Equal((Half)(-2.0f), MemoryMarshal.Cast<CudaComplexHalf, Half>(MemoryMarshal.CreateSpan(ref ch, 1))[1]);
        Assert.Equal((BFloat16)3.0f, MemoryMarshal.Cast<CudaComplexBFloat16, BFloat16>(MemoryMarshal.CreateSpan(ref cb, 1))[0]);
        Assert.Equal((BFloat16)(-4.0f), MemoryMarshal.Cast<CudaComplexBFloat16, BFloat16>(MemoryMarshal.CreateSpan(ref cb, 1))[1]);
    }

    [Fact]
    public void ConstructorsAccessorsEqualityAndOperatorsWork()
    {
        var z = new CudaComplexDouble(2.0);
        Assert.Equal(2.0, z.real());
        Assert.Equal(0.0, z.imag());
        z.real(3.0);
        z.imag(4.0);
        Assert.Equal(3.0, CudaCalls.real(z));
        Assert.Equal(4.0, CudaCalls.imag(z));
        Assert.Equal("(3,4)", z.ToString());
        Assert.Equal(z, +z);
        Assert.Equal(new CudaComplexDouble(-3.0, -4.0), -z);
        Assert.Equal(new CudaComplexDouble(5.0, 4.0), z + 2.0);
        Assert.Equal(new CudaComplexDouble(5.0, 4.0), 2.0 + z);
        Assert.Equal(new CudaComplexDouble(1.0, 4.0), z - 2.0);
        Assert.Equal(new CudaComplexDouble(-1.0, -4.0), 2.0 - z);
        Assert.Equal(new CudaComplexDouble(6.0, 8.0), z * 2.0);
        Assert.Equal(new CudaComplexDouble(6.0, 8.0), 2.0 * z);
        Assert.Equal(new CudaComplexDouble(1.5, 2.0), z / 2.0);
        Assert.Equal(new CudaComplexDouble(0.12, -0.16), 1.0 / z);

        Assert.True(new CudaComplexDouble(2.0, 0.0) == 2.0);
        Assert.True(2.0 == new CudaComplexDouble(2.0, -0.0));
        Assert.True(new CudaComplexDouble(2.0, 1.0) != 2.0);
        Assert.True(2.0 != new CudaComplexDouble(2.0, 1.0));
        var nan = new CudaComplexDouble(double.NaN, 0.0);
        var nanOther = nan;
        Assert.False(nan == nanOther);
        Assert.True(nan != nanOther);
        Assert.True(nan.Equals(nan));
        Assert.Equal(nan.GetHashCode(), new CudaComplexDouble(double.NaN, -0.0).GetHashCode());
    }

    [Fact]
    public void ConversionsBetweenAllFourTypesWork()
    {
        var ch = new CudaComplexHalf((Half)1.5f, (Half)(-2.5f));
        CudaComplexFloat cfFromHalf = ch;
        CudaComplexDouble cdFromHalf = ch;
        Assert.Equal(new CudaComplexFloat(1.5f, -2.5f), cfFromHalf);
        Assert.Equal(new CudaComplexDouble(1.5, -2.5), cdFromHalf);

        var cb = new CudaComplexBFloat16((BFloat16)3.0f, (BFloat16)(-4.0f));
        CudaComplexFloat cfFromBf16 = cb;
        CudaComplexDouble cdFromBf16 = cb;
        Assert.Equal(new CudaComplexFloat(3.0f, -4.0f), cfFromBf16);
        Assert.Equal(new CudaComplexDouble(3.0, -4.0), cdFromBf16);

        CudaComplexDouble cdFromFloat = cfFromHalf;
        Assert.Equal(cdFromHalf, cdFromFloat);
        Assert.Equal(cfFromHalf, (CudaComplexFloat)cdFromFloat);
        Assert.Equal(ch, (CudaComplexHalf)cfFromHalf);
        Assert.Equal(ch, (CudaComplexHalf)cdFromHalf);
        Assert.Equal(cb, (CudaComplexBFloat16)cfFromBf16);
        Assert.Equal(cb, (CudaComplexBFloat16)cdFromBf16);
        Assert.Equal(new CudaComplexHalf((Half)3.0f, (Half)(-4.0f)), (CudaComplexHalf)cb);
        Assert.Equal(new CudaComplexBFloat16((BFloat16)1.5f, (BFloat16)(-2.5f)), (CudaComplexBFloat16)ch);
    }

    [Fact]
    public void MultiplyAppliesC23InfinityAndNanRecovery()
    {
        var prodD = new CudaComplexDouble(double.PositiveInfinity, double.NaN) * new CudaComplexDouble(2.0, 3.0);
        Assert.Equal(double.PositiveInfinity, prodD.real());
        Assert.Equal(double.PositiveInfinity, prodD.imag());

        var prodOverflowD = new CudaComplexDouble(1e308, double.NaN) * new CudaComplexDouble(1e308, 0.0);
        Assert.Equal(double.PositiveInfinity, prodOverflowD.real());
        Assert.True(double.IsNaN(prodOverflowD.imag()));

        var prodF = new CudaComplexFloat(float.PositiveInfinity, float.NaN) * new CudaComplexFloat(2.0f, 3.0f);
        Assert.Equal(float.PositiveInfinity, prodF.real());
        Assert.Equal(float.PositiveInfinity, prodF.imag());

        var prodH = new CudaComplexHalf(Half.PositiveInfinity, Half.NaN) * new CudaComplexHalf((Half)2.0f, (Half)3.0f);
        Assert.Equal(Half.PositiveInfinity, prodH.real());
        Assert.Equal(Half.PositiveInfinity, prodH.imag());

        var bfInf = new BFloat16(0x7F80);
        var bfNan = new BFloat16(0x7FC0);
        var prodB = new CudaComplexBFloat16(bfInf, bfNan) * new CudaComplexBFloat16((BFloat16)2.0f, (BFloat16)3.0f);
        Assert.True(float.IsPositiveInfinity(prodB.real().ToSingle()));
        Assert.True(float.IsPositiveInfinity(prodB.imag().ToSingle()));
    }

    [Fact]
    public void DivideAppliesFastPathScalingAndRecovery()
    {
        // Axis-aligned fast path preserves a tiny subnormal beside a huge component.
        var fastF = new CudaComplexFloat(3e38f, float.Epsilon) / new CudaComplexFloat(1.0f, 0.0f);
        Assert.Equal(3e38f, fastF.real());
        Assert.Equal(float.Epsilon, fastF.imag());

        var fastImagF = new CudaComplexFloat(1.0f, 2.0f) / new CudaComplexFloat(0.0f, 1.0f);
        Assert.Equal(2.0f, fastImagF.real());
        Assert.Equal(-1.0f, fastImagF.imag());

        var fastD = new CudaComplexDouble(1e308, double.Epsilon) / new CudaComplexDouble(1.0, 0.0);
        Assert.Equal(1e308, fastD.real());
        Assert.Equal(double.Epsilon, fastD.imag());

        // Dividend + denominator scaling prevents overflow and underflow.
        Assert.Equal(
            new CudaComplexDouble(1.0, 0.0),
            new CudaComplexDouble(1e308, 1e308) / new CudaComplexDouble(1e308, 1e308));
        Assert.Equal(
            new CudaComplexDouble(0.5, -0.5),
            new CudaComplexDouble(1e-320, 0.0) / new CudaComplexDouble(1e-320, 1e-320));
        Assert.Equal(
            new CudaComplexFloat(0.5f, -0.5f),
            new CudaComplexFloat(1e-40f, 0.0f) / new CudaComplexFloat(1e-40f, 1e-40f));
        Assert.Equal(
            new CudaComplexHalf(Half.One, Half.Zero),
            new CudaComplexHalf(Half.MaxValue, Half.MaxValue) / new CudaComplexHalf(Half.MaxValue, Half.MaxValue));
        var bfHuge = (BFloat16)1e38f;
        Assert.Equal(
            new CudaComplexBFloat16((BFloat16)1.0f, default),
            new CudaComplexBFloat16(bfHuge, bfHuge) / new CudaComplexBFloat16(bfHuge, bfHuge));

        // C23 Annex G.5.2 infinity / zero recovery.
        var divZero = new CudaComplexDouble(1.0, 0.0) / new CudaComplexDouble(0.0, 0.0);
        Assert.Equal(double.PositiveInfinity, divZero.real());
        Assert.True(double.IsNaN(divZero.imag()));

        var divNegZero = new CudaComplexDouble(1.0, 2.0) / new CudaComplexDouble(-0.0, 0.0);
        Assert.Equal(double.NegativeInfinity, divNegZero.real());
        Assert.Equal(double.NegativeInfinity, divNegZero.imag());

        var infOverFinite = new CudaComplexDouble(double.PositiveInfinity, double.NaN) / new CudaComplexDouble(1.0, 1.0);
        Assert.Equal(double.PositiveInfinity, infOverFinite.real());
        Assert.Equal(double.NegativeInfinity, infOverFinite.imag());

        var finiteOverInf = new CudaComplexDouble(1.0, -1.0) / new CudaComplexDouble(double.NegativeInfinity, double.PositiveInfinity);
        AssertNegZero(finiteOverInf.real());
        AssertPosZero(finiteOverInf.imag());
    }

    [Fact]
    public void ValueOpsHandleSpecialValuesAndEdgeCases()
    {
        var conj = CudaCalls.conj(new CudaComplexDouble(1.0, 0.0));
        Assert.Equal(1.0, conj.real());
        AssertNegZero(conj.imag());

        Assert.Equal(double.PositiveInfinity, CudaCalls.norm(new CudaComplexDouble(double.PositiveInfinity, double.NaN)));
        Assert.Equal(double.PositiveInfinity, CudaCalls.norm(new CudaComplexDouble(double.NaN, double.NegativeInfinity)));
        Assert.Equal(25.0, CudaCalls.norm(new CudaComplexDouble(3.0, 4.0)));
        Assert.Equal(5.0, CudaCalls.abs(new CudaComplexDouble(3.0, 4.0)));
        Assert.Equal(5.0f, CudaCalls.abs(new CudaComplexFloat(3.0f, 4.0f)));
        Assert.Equal(Math.PI / 2.0, CudaCalls.arg(new CudaComplexDouble(0.0, 2.0)));
        Assert.Equal((Half)5.0f, CudaCalls.abs(new CudaComplexHalf((Half)3.0f, (Half)4.0f)));
        Assert.Equal((BFloat16)5.0f, CudaCalls.abs(new CudaComplexBFloat16((BFloat16)3.0f, (BFloat16)4.0f)));

        var p1 = CudaCalls.proj(new CudaComplexDouble(1.0, double.NegativeInfinity));
        Assert.Equal(double.PositiveInfinity, p1.real());
        AssertNegZero(p1.imag());
        var p2 = CudaCalls.proj(new CudaComplexDouble(double.NaN, 1.0));
        Assert.True(double.IsNaN(p2.real()));
        Assert.Equal(1.0, p2.imag());

        Assert.Equal(new CudaComplexDouble(2.0, 0.0), CudaCalls.polar(2.0));
        var polNegZero = CudaCalls.polar(-0.0, 0.0);
        Assert.True(double.IsNaN(polNegZero.real()) && double.IsNaN(polNegZero.imag()));
        var polInfZero = CudaCalls.polar(double.PositiveInfinity, 0.0);
        Assert.Equal(double.PositiveInfinity, polInfZero.real());
        AssertPosZero(polInfZero.imag());
        var polInfNan = CudaCalls.polar(double.PositiveInfinity, double.NaN);
        Assert.Equal(double.PositiveInfinity, polInfNan.real());
        Assert.True(double.IsNaN(polInfNan.imag()));
        var polInfInf = CudaCalls.polar(double.PositiveInfinity, double.PositiveInfinity);
        Assert.Equal(double.PositiveInfinity, polInfInf.real());
        Assert.True(double.IsNaN(polInfInf.imag()));
        var polOneInf = CudaCalls.polar(1.0, double.PositiveInfinity);
        Assert.True(double.IsNaN(polOneInf.real()) && double.IsNaN(polOneInf.imag()));
    }

    [Fact]
    public void ExpLogLog10PowAndSqrtMatchC23BranchCuts()
    {
        var expNegInfNan = CudaCalls.exp(new CudaComplexDouble(double.NegativeInfinity, double.NaN));
        AssertPosZero(expNegInfNan.real());
        AssertPosZero(expNegInfNan.imag());
        var expPosInfInf = CudaCalls.exp(new CudaComplexDouble(double.PositiveInfinity, double.PositiveInfinity));
        Assert.Equal(double.PositiveInfinity, expPosInfInf.real());
        Assert.True(double.IsNaN(expPosInfInf.imag()));
        var expNanPosZero = CudaCalls.exp(new CudaComplexDouble(double.NaN, 0.0));
        Assert.True(double.IsNaN(expNanPosZero.real()));
        AssertPosZero(expNanPosZero.imag());

        var logNegZero = CudaCalls.log(new CudaComplexDouble(-0.0, 0.0));
        Assert.Equal(double.NegativeInfinity, logNegZero.real());
        Assert.Equal(Math.PI, logNegZero.imag());
        var logPosZero = CudaCalls.log(new CudaComplexDouble(0.0, 0.0));
        Assert.Equal(double.NegativeInfinity, logPosZero.real());
        AssertPosZero(logPosZero.imag());
        Assert.Equal(new CudaComplexDouble(1.0, 0.0), CudaCalls.log10(new CudaComplexDouble(10.0, 0.0)));

        var powCC = CudaCalls.pow(new CudaComplexDouble(2.0, 0.0), new CudaComplexDouble(3.0, 0.0));
        AssertClose(8.0, powCC.real(), 1e-14);
        AssertPosZero(powCC.imag());
        Assert.Equal(new CudaComplexDouble(0.0, 0.0), CudaCalls.pow(new CudaComplexDouble(0.0, 0.0), 2.0));
        var powSC = CudaCalls.pow(2.0, new CudaComplexDouble(3.0, 0.0));
        AssertClose(8.0, powSC.real(), 1e-14);
        AssertPosZero(powSC.imag());

        Assert.Equal(new CudaComplexDouble(2.0, 1.0), CudaCalls.sqrt(new CudaComplexDouble(3.0, 4.0)));
        var sqrtNegPosZero = CudaCalls.sqrt(new CudaComplexDouble(-4.0, 0.0));
        AssertPosZero(sqrtNegPosZero.real());
        Assert.Equal(2.0, sqrtNegPosZero.imag());
        var sqrtNegNegZero = CudaCalls.sqrt(new CudaComplexDouble(-4.0, -0.0));
        AssertPosZero(sqrtNegNegZero.real());
        Assert.Equal(-2.0, sqrtNegNegZero.imag());
        var sqrtNegInfNan = CudaCalls.sqrt(new CudaComplexDouble(double.NegativeInfinity, double.NaN));
        Assert.True(double.IsNaN(sqrtNegInfNan.real()) && double.IsInfinity(sqrtNegInfNan.imag()));
        var sqrtNanPosInf = CudaCalls.sqrt(new CudaComplexDouble(double.NaN, double.PositiveInfinity));
        Assert.Equal(double.PositiveInfinity, sqrtNanPosInf.real());
        Assert.Equal(double.PositiveInfinity, sqrtNanPosInf.imag());
        var sqrtHuge = CudaCalls.sqrt(new CudaComplexDouble(1e308, 1e308));
        Assert.True(double.IsFinite(sqrtHuge.real()) && double.IsFinite(sqrtHuge.imag()));
    }

    // u = sqrt((|x| + r) / 2) and v = |y| / (2u), r = sqrt(x^2 + y^2), taken with 60 decimal digits from the exact
    // binary value of the inputs and rounded once. Each part has to be within 4 units in the last place of these.
    [Theory]
    [InlineData(1e308, 1e308, 1.09868411346781e+154, 4.5508986056222734e+153)]
    [InlineData(1e-310, 1e-310, 1.0986841134678082e-155, 4.5508986056222663e-156)]
    [InlineData(1e308, 1e-300, 1e+154, 0.0)]
    [InlineData(4e-320, 3e-320, 2.12130853539085e-160, 7.0710284513028335e-161)]
    [InlineData(3.0, 4.0, 2.0, 1.0)]
    public void SqrtOfDoubleComplexHoldsAtEveryMagnitude(double x, double y, double u, double v)
    {
        foreach (var signedX in new[] { x, -x })
        {
            foreach (var signedY in new[] { y, -y })
            {
                var root = CudaCalls.sqrt(new CudaComplexDouble(signedX, signedY));

                AssertWithinFourUlp(signedX >= 0.0 ? u : v, root.real());
                AssertWithinFourUlp(Math.CopySign(signedX >= 0.0 ? v : u, signedY), root.imag());
            }
        }
    }

    [Theory]
    [InlineData(3e38f, 3e38f, 1.9029766711407542e+19f, 7.882387864409866e+18f)]
    [InlineData(1e-40f, 2e-40f, 1.2720187166003692e-20f, 7.861532619639644e-21f)]
    [InlineData(3e38f, 1e-40f, 1.7320507716308828e+19f, 0.0f)]
    [InlineData(3.0f, 4.0f, 2.0f, 1.0f)]
    public void SqrtOfFloatComplexHoldsAtEveryMagnitude(float x, float y, float u, float v)
    {
        foreach (var signedX in new[] { x, -x })
        {
            foreach (var signedY in new[] { y, -y })
            {
                var root = CudaCalls.sqrt(new CudaComplexFloat(signedX, signedY));

                AssertWithinFourUlp(signedX >= 0.0f ? u : v, root.real());
                AssertWithinFourUlp(MathF.CopySign(signedX >= 0.0f ? v : u, signedY), root.imag());
            }
        }
    }

    [Fact]
    public void TrigAndHyperbolicMatchC23SpecialValues()
    {
        var coshZero = CudaCalls.cosh(new CudaComplexDouble(-0.0, 0.0));
        Assert.Equal(1.0, coshZero.real());
        AssertNegZero(coshZero.imag());
        var coshNegInfZero = CudaCalls.cosh(new CudaComplexDouble(double.NegativeInfinity, 0.0));
        Assert.Equal(double.PositiveInfinity, coshNegInfZero.real());
        AssertNegZero(coshNegInfZero.imag());

        var sinhZeroInf = CudaCalls.sinh(new CudaComplexDouble(0.0, double.PositiveInfinity));
        AssertPosZero(sinhZeroInf.real());
        Assert.True(double.IsNaN(sinhZeroInf.imag()));

        var tanhPos = CudaCalls.tanh(new CudaComplexDouble(400.0, 0.5));
        Assert.Equal(1.0, tanhPos.real());
        AssertPosZero(tanhPos.imag());
        var tanhNeg = CudaCalls.tanh(new CudaComplexDouble(400.0, 2.0));
        Assert.Equal(1.0, tanhNeg.real());
        AssertNegZero(tanhNeg.imag());
        var tanhZeroNan = CudaCalls.tanh(new CudaComplexDouble(0.0, double.NaN));
        Assert.True(double.IsNaN(tanhZeroNan.real()) && double.IsNaN(tanhZeroNan.imag()));
        var tanhLargeImag = CudaCalls.tanh(new CudaComplexDouble(double.PositiveInfinity, 1e308));
        Assert.Equal(1.0, tanhLargeImag.real());
        Assert.Equal(0.0, tanhLargeImag.imag());

        var cosZero = CudaCalls.cos(new CudaComplexDouble(0.0, 0.0));
        Assert.Equal(1.0, cosZero.real());
        AssertNegZero(cosZero.imag());
        var sinZero = CudaCalls.sin(new CudaComplexDouble(-0.0, 0.0));
        AssertNegZero(sinZero.real());
        AssertPosZero(sinZero.imag());
        var tanPosInf = CudaCalls.tan(new CudaComplexDouble(0.0, double.PositiveInfinity));
        AssertPosZero(tanPosInf.real());
        Assert.Equal(1.0, tanPosInf.imag());
    }

    [Fact]
    public void InverseTrigAndHyperbolicMatchC23BranchCutsAndLargeValues()
    {
        var acosZeroNan = CudaCalls.acos(new CudaComplexDouble(0.0, double.NaN));
        Assert.Equal(Math.PI / 2.0, acosZeroNan.real());
        Assert.True(double.IsNaN(acosZeroNan.imag()));
        var acosNegBranch = CudaCalls.acos(new CudaComplexDouble(-2.0, 0.0));
        Assert.Equal(Math.PI, acosNegBranch.real());
        Assert.True(acosNegBranch.imag() < 0.0);
        var acosHuge = CudaCalls.acos(new CudaComplexDouble(1e308, 1e308));
        AssertClose(Math.PI / 4.0, acosHuge.real(), 1e-14);
        AssertClose(-710.2359294130059, acosHuge.imag(), 1e-12);

        var asinHuge = CudaCalls.asin(new CudaComplexDouble(1e308, 1e308));
        AssertClose(Math.PI / 4.0, asinHuge.real(), 1e-14);
        AssertClose(710.2359294130059, asinHuge.imag(), 1e-12);

        var asinhCutPos = CudaCalls.asinh(new CudaComplexDouble(0.0, 2.0));
        Assert.True(asinhCutPos.real() > 0.0);
        AssertClose(Math.PI / 2.0, asinhCutPos.imag(), 1e-14);
        var asinhCutNeg = CudaCalls.asinh(new CudaComplexDouble(-0.0, 2.0));
        Assert.True(asinhCutNeg.real() < 0.0);
        AssertClose(Math.PI / 2.0, asinhCutNeg.imag(), 1e-14);
        var asinhHuge = CudaCalls.asinh(new CudaComplexDouble(1e308, 1e308));
        AssertClose(710.2359294130059, asinhHuge.real(), 1e-12);
        AssertClose(Math.PI / 4.0, asinhHuge.imag(), 1e-14);

        AssertAcoshAtanhAndAtan();
    }

    private static void AssertAcoshAtanhAndAtan()
    {
        var acoshCutPos = CudaCalls.acosh(new CudaComplexDouble(-2.0, 0.0));
        Assert.True(acoshCutPos.real() > 0.0);
        Assert.Equal(Math.PI, acoshCutPos.imag());
        var acoshCutNeg = CudaCalls.acosh(new CudaComplexDouble(-2.0, -0.0));
        Assert.True(acoshCutNeg.real() > 0.0);
        Assert.Equal(-Math.PI, acoshCutNeg.imag());
        var acoshZero = CudaCalls.acosh(new CudaComplexDouble(-0.0, 0.0));
        AssertPosZero(acoshZero.real());
        Assert.Equal(Math.PI / 2.0, acoshZero.imag());

        var atanhZeroNan = CudaCalls.atanh(new CudaComplexDouble(-0.0, double.NaN));
        AssertNegZero(atanhZeroNan.real());
        Assert.True(double.IsNaN(atanhZeroNan.imag()));
        var atanhOne = CudaCalls.atanh(new CudaComplexDouble(1.0, 0.0));
        Assert.Equal(double.PositiveInfinity, atanhOne.real());
        AssertPosZero(atanhOne.imag());
        var atanhNearPole = CudaCalls.atanh(new CudaComplexDouble(1.0, 1e-200));
        AssertClose(230.60508288968455, atanhNearPole.real(), 1e-12);
        AssertClose(Math.PI / 4.0, atanhNearPole.imag(), 1e-14);

        var atanPosI = CudaCalls.atan(new CudaComplexDouble(0.0, 1.0));
        AssertPosZero(atanPosI.real());
        Assert.Equal(double.PositiveInfinity, atanPosI.imag());
    }

    [Fact]
    public void FloatHalfAndBFloat16TranscendentalsPromoteAndRound()
    {
        var cf = new CudaComplexFloat(3.0f, 4.0f);
        Assert.Equal(new CudaComplexFloat(2.0f, 1.0f), CudaCalls.sqrt(cf));
        Assert.Equal(new CudaComplexFloat(1.0f, 0.0f), CudaCalls.log10(new CudaComplexFloat(10.0f, 0.0f)));
        AssertClose(MathF.PI / 4.0f, CudaCalls.asin(new CudaComplexFloat(1e38f, 1e38f)).real(), 1e-5);
        Assert.Equal(new CudaComplexFloat(8.0f, 0.0f), CudaCalls.pow(new CudaComplexFloat(2.0f, 0.0f), 3.0f));
        Assert.Equal(new CudaComplexFloat(8.0f, 0.0f), CudaCalls.pow(2.0f, new CudaComplexFloat(3.0f, 0.0f)));

        AssertHalfComplexTrig();
        AssertBFloat16ComplexTrig();
    }

    private static void AssertHalfComplexTrig()
    {
        var ch = new CudaComplexHalf((Half)3.0f, (Half)4.0f);
        Assert.Equal(new CudaComplexHalf((Half)2.0f, Half.One), CudaCalls.sqrt(ch));
        Assert.Equal(new CudaComplexHalf((Half)8.0f, Half.Zero), CudaCalls.pow(new CudaComplexHalf((Half)2.0f, Half.Zero), (Half)3.0f));
        Assert.Equal(new CudaComplexHalf((Half)8.0f, Half.Zero), CudaCalls.pow((Half)2.0f, new CudaComplexHalf((Half)3.0f, Half.Zero)));
        AssertClose(1.0, (double)CudaCalls.exp(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.log(new CudaComplexHalf(Half.One, Half.Zero)).real(), 1e-3);
        AssertClose(1.0, (double)CudaCalls.log10(new CudaComplexHalf((Half)10.0f, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.sin(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(1.0, (double)CudaCalls.cos(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.tan(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.sinh(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(1.0, (double)CudaCalls.cosh(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.tanh(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.asin(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(Math.PI / 2.0, (double)CudaCalls.acos(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.atan(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.asinh(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.acosh(new CudaComplexHalf(Half.One, Half.Zero)).real(), 1e-3);
        AssertClose(0.0, (double)CudaCalls.atanh(new CudaComplexHalf(Half.Zero, Half.Zero)).real(), 1e-3);
    }

    private static void AssertBFloat16ComplexTrig()
    {
        var cb = new CudaComplexBFloat16((BFloat16)3.0f, (BFloat16)4.0f);
        Assert.Equal(new CudaComplexBFloat16((BFloat16)2.0f, (BFloat16)1.0f), CudaCalls.sqrt(cb));
        Assert.Equal(new CudaComplexBFloat16((BFloat16)8.0f, default), CudaCalls.pow(new CudaComplexBFloat16((BFloat16)2.0f, default), (BFloat16)3.0f));
        Assert.Equal(new CudaComplexBFloat16((BFloat16)8.0f, default), CudaCalls.pow((BFloat16)2.0f, new CudaComplexBFloat16((BFloat16)3.0f, default)));
        AssertClose(1.0, CudaCalls.exp(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.log(new CudaComplexBFloat16((BFloat16)1.0f, default)).real().ToSingle(), 1e-2);
        AssertClose(1.0, CudaCalls.log10(new CudaComplexBFloat16((BFloat16)10.0f, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.sin(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(1.0, CudaCalls.cos(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.tan(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.sinh(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(1.0, CudaCalls.cosh(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.tanh(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.asin(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(Math.PI / 2.0, CudaCalls.acos(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.atan(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.asinh(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.acosh(new CudaComplexBFloat16((BFloat16)1.0f, default)).real().ToSingle(), 1e-2);
        AssertClose(0.0, CudaCalls.atanh(new CudaComplexBFloat16(default, default)).real().ToSingle(), 1e-2);
    }

    private static (int Size, int Offset, int ProbeSize) Measure<T>()
        where T : struct
    {
        var probe = default(AlignmentProbe<T>);
        var offset = (int)Unsafe.ByteOffset(ref Unsafe.As<AlignmentProbe<T>, byte>(ref probe), ref Unsafe.As<T, byte>(ref probe.Value));
        return (Unsafe.SizeOf<T>(), offset, Unsafe.SizeOf<AlignmentProbe<T>>());
    }

    private static void AssertPosZero(double value) =>
        Assert.Equal(0x0000000000000000UL, BitConverter.DoubleToUInt64Bits(value));

    private static void AssertNegZero(double value) =>
        Assert.Equal(0x8000000000000000UL, BitConverter.DoubleToUInt64Bits(value));

    private static void AssertWithinFourUlp(double expected, double actual)
    {
        var ulp = Math.BitIncrement(Math.Abs(expected)) - Math.Abs(expected);
        Assert.Equal(double.IsNegative(expected), double.IsNegative(actual));
        AssertClose(expected, actual, 4.0 * ulp);
    }

    private static void AssertWithinFourUlp(float expected, float actual)
    {
        var ulp = MathF.BitIncrement(MathF.Abs(expected)) - MathF.Abs(expected);
        Assert.Equal(float.IsNegative(expected), float.IsNegative(actual));
        AssertClose(expected, actual, 4.0f * ulp);
    }

    private static void AssertClose(double expected, double actual, double tolerance) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance, $"Expected {expected} ± {tolerance}, got {actual}");

    [StructLayout(LayoutKind.Sequential)]
    private struct AlignmentProbe<T>
        where T : struct
    {
        public byte Leading;
        public T Value;
    }
}
