using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class ComplexTests
{
    [Fact]
    public void C01ConjfFlipsZeroSignBit() =>
        AssertFloat2(0x3f800000U, 0x80000000U, CudaCalls.cuConjf(F2(0x3f800000U, 0x00000000U)));

    [Fact]
    public void C02CaddfTieRoundsToEven() =>
        AssertFloat2(0x3f800000U, 0x00000000U, CudaFloat.cuCaddf(F2(0x3f800000U, 0x00000000U), F2(0x33800000U, 0x00000000U)));

    [Fact]
    public void C03CsubfPreservesNegativeZero() =>
        AssertFloat2(0x80000000U, 0x00000000U, CudaFloat.cuCsubf(F2(0x80000000U, 0x3f800000U), F2(0x00000000U, 0x3f800000U)));

    [Fact]
    public void C04DoubleToFloatRoundsAndOverflowsToInfinity() =>
        AssertFloat2(0x3f800001U, 0xff800000U, CudaFloat.cuComplexDoubleToFloat(D2(0x3ff0000010000004UL, 0xfe37e43c8800759cUL)));

    [Fact]
    public void C05FloatToDoubleWidensExactBitsAndSign() =>
        AssertDouble2(0x3fb99999a0000000UL, 0x8000000000000000UL, CudaFloat.cuComplexFloatToDouble(F2(0x3dcccccdU, 0x80000000U)));

    [Fact]
    public void C06CmulfDoesNotFuse() =>
        AssertFloat2(0x39800000U, 0x40000c00U, CudaFloat.cuCmulf(F2(0x3f800800U, 0x3f800800U), F2(0x3f800800U, 0x3f800000U)));

    [Fact]
    public void C07CmulDoesNotFuse() =>
        AssertDouble2(
            0x3e40000000000000UL,
            0x4000000003000000UL,
            CudaCalls.cuCmul(D2(0x3ff0000002000000UL, 0x3ff0000002000000UL), D2(0x3ff0000002000000UL, 0x3ff0000000000000UL)));

    [Fact]
    public void C08CfmafUsesHipOrder() =>
        AssertFloat2(
            0x4b7fffffU,
            0x4b800000U,
            CudaFloat.cuCfmaf(F2(0x4b800000U, 0x3f800000U), F2(0x3f800000U, 0x3f800000U), F2(0x3f800000U, 0x00000000U)));

    [Fact]
    public void C09CfmaUsesHipOrder() =>
        AssertDouble2(
            0x433fffffffffffffUL,
            0x4340000000000000UL,
            CudaCalls.cuCfma(
                D2(0x4340000000000000UL, 0x3ff0000000000000UL),
                D2(0x3ff0000000000000UL, 0x3ff0000000000000UL),
                D2(0x3ff0000000000000UL, 0x0000000000000000UL)));

    [Fact]
    public void C10CdivfAvoidsIntermediateOverflow() =>
        AssertFloat2(0x3f800000U, 0x00000000U, CudaFloat.cuCdivf(F2(0x61821ab1U, 0x61ad78ecU), F2(0x61821ab1U, 0x61ad78ecU)));

    [Fact]
    public void C11CdivfAvoidsIntermediateUnderflow() =>
        AssertFloat2(0x3f800000U, 0x00000000U, CudaFloat.cuCdivf(F2(0x0da24260U, 0x00000000U), F2(0x0da24260U, 0x00000000U)));

    [Fact]
    public void C12CdivAvoidsIntermediateOverflow() =>
        AssertDouble2(
            0x3ff0000000000000UL,
            0x0000000000000000UL,
            CudaCalls.cuCdiv(D2(0x6974e718d7d7625aUL, 0x6974e718d7d7625aUL), D2(0x6974e718d7d7625aUL, 0x6974e718d7d7625aUL)));

    [Fact]
    public void C13CdivAvoidsIntermediateUnderflow() =>
        AssertDouble2(
            0x3ff0000000000000UL,
            0x0000000000000000UL,
            CudaCalls.cuCdiv(D2(0x16687e92154ef7acUL, 0x0000000000000000UL), D2(0x16687e92154ef7acUL, 0x0000000000000000UL)));

    [Fact]
    public void C14CdivfTieRoundsDownToEven() =>
        AssertFloat2(0x3f000000U, 0xbeffffffU, CudaFloat.cuCdivf(F2(0x3f800000U, 0x33800000U), F2(0x3f800000U, 0x3f800000U)));

    [Fact]
    public void C15CdivfTieRoundsUpToEven() =>
        AssertFloat2(0x3f000002U, 0xbf000000U, CudaFloat.cuCdivf(F2(0x3f800001U, 0x33800000U), F2(0x3f800000U, 0x3f800000U)));

    [Fact]
    public void C16CdivfPreservesExactCancellation() =>
        AssertFloat2(0x32fff000U, 0xbf800800U, CudaFloat.cuCdivf(F2(0x3f800800U, 0xbf801000U), F2(0x3f800800U, 0x3f800000U)));

    [Fact]
    public void C17CdivfExactZeroImagIsPositiveZero() =>
        AssertFloat2(0xbf800000U, 0x00000000U, CudaFloat.cuCdivf(F2(0x3f800000U, 0xbf800000U), F2(0xbf800000U, 0x3f800000U)));

    [Fact]
    public void C18CdivfBothNegativeZeroTermsGiveNegativeZeroReal() =>
        AssertFloat2(0x80000000U, 0x00000000U, CudaFloat.cuCdivf(F2(0x80000000U, 0x80000000U), F2(0x3f800000U, 0x00000000U)));

    [Fact]
    public void C19CdivfZeroDivisorUsesHipFallback() =>
        AssertFloat2(0x0U, 0x0U, CudaFloat.cuCdivf(F2(0x3f800000U, 0x3f800000U), F2(0x00000000U, 0x00000000U)), anyNaNX: true, anyNaNY: true);

    [Fact]
    public void C20CdivfInfiniteDividendUsesHipFallback() =>
        AssertFloat2(0x7f800000U, 0x0U, CudaFloat.cuCdivf(F2(0x7f800000U, 0x00000000U), F2(0x3f800000U, 0x00000000U)), anyNaNY: true);

    [Fact]
    public void C21CabsfAvoidsIntermediateOverflow() =>
        AssertSingle(0x61d8d727U, CudaFloat.cuCabsf(F2(0x61821ab1U, 0x61ad78ecU)));

    [Fact]
    public void C22CabsfAvoidsIntermediateUnderflow() =>
        AssertSingle(0x0ecad2f8U, CudaFloat.cuCabsf(F2(0x0e736390U, 0x0ea24260U)));

    [Fact]
    public void C23CabsAvoidsIntermediateOverflow() =>
        AssertDouble(0x699a20df0dcd3af0UL, CudaCalls.cuCabs(D2(0x698f5aa543c31387UL, 0x6994e718d7d7625aUL)));

    [Fact]
    public void C24CabsfInfinityWinsOverNaN() =>
        AssertSingle(0x7f800000U, CudaFloat.cuCabsf(F2(0x7f800000U, 0x7fc00000U)));

    [Fact]
    public void C25CabsReturnsNaNWhenFiniteAndNaN() =>
        Assert.True(double.IsNaN(CudaCalls.cuCabs(D2(0x7ff8000000000000UL, 0x3ff0000000000000UL))));

    [Fact]
    public void C26FtzCaddfFlushesDenormalInput() =>
        AssertFloat2(0x00000000U, 0x00000000U, CudaFloatFtz.cuCaddf(F2(0x00000001U, 0x00000000U), F2(0x00000000U, 0x00000000U)));

    [Fact]
    public void C27CrealfAndCimagfReturnComponents()
    {
        var z = F2(0x3f800000U, 0x40000000U);
        AssertSingle(0x3f800000U, CudaCalls.cuCrealf(z));
        AssertSingle(0x40000000U, CudaCalls.cuCimagf(z));
    }

    [Fact]
    public void C28MakeFloatComplexAndMakeComplexSetComponents()
    {
        AssertFloat2(0x3f800000U, 0x40000000U, CudaCalls.make_cuFloatComplex(1f, 2f));
        AssertFloat2(0x40400000U, 0x40800000U, CudaCalls.make_cuComplex(3f, 4f));
    }

    [Fact]
    public void C29MakeDoubleComplexCrealAndCimagRoundTrip()
    {
        var z = CudaCalls.make_cuDoubleComplex(1.0, 2.0);
        AssertDouble2(0x3ff0000000000000UL, 0x4000000000000000UL, z);
        AssertDouble(0x3ff0000000000000UL, CudaCalls.cuCreal(z));
        AssertDouble(0x4000000000000000UL, CudaCalls.cuCimag(z));
    }

    [Fact]
    public void C30ConjFlipsZeroSignBit() =>
        AssertDouble2(
            0x3ff0000000000000UL,
            0x8000000000000000UL,
            CudaCalls.cuConj(D2(0x3ff0000000000000UL, 0x0000000000000000UL)));

    [Fact]
    public void C31CaddAddsDoubleComponents() =>
        AssertDouble2(
            0x3ff0000000000000UL,
            0x4008000000000000UL,
            CudaCalls.cuCadd(D2(0x3ff0000000000000UL, 0x4000000000000000UL), D2(0x3ca0000000000000UL, 0x3ff0000000000000UL)));

    [Fact]
    public void C32CsubSubtractsDoubleComponents() =>
        AssertDouble2(
            0x4000000000000000UL,
            0xc000000000000000UL,
            CudaCalls.cuCsub(D2(0x4008000000000000UL, 0x3ff0000000000000UL), D2(0x3ff0000000000000UL, 0x4008000000000000UL)));

    [Fact]
    public void C33CdivfUnderflowToZeroPreservesSign() =>
        AssertFloat2(0x80000000U, 0x00000000U, CudaFloat.cuCdivf(F2(0x80000001U, 0x00000000U), F2(0x71800000U, 0x00000000U)));

    [Fact]
    public void C34CdivfBothNegativeZeroImagTermsGiveNegativeZeroImag() =>
        AssertFloat2(0x00000000U, 0x80000000U, CudaFloat.cuCdivf(F2(0x00000000U, 0x80000000U), F2(0x3f800000U, 0x00000000U)));

    [Fact]
    public void C35FtzCmulfFlushesIntermediateProducts() =>
        AssertFloat2(0x00000000U, 0x00000000U, CudaFloatFtz.cuCmulf(F2(0x20000000U, 0x20000000U), F2(0x1f800000U, 0x1f800000U)));

    [Fact]
    public void C36FtzCfmafFlushesIntermediateProducts() =>
        AssertFloat2(
            0x00000000U,
            0x00000000U,
            CudaFloatFtz.cuCfmaf(F2(0x20000000U, 0x20000000U), F2(0x1f800000U, 0x1f800000U), F2(0x00000000U, 0x00000000U)));

    [Fact]
    public void C37FtzCdivfFlushesDenormalInputs() =>
        AssertFloat2(
            0x0U,
            0x0U,
            CudaFloatFtz.cuCdivf(F2(0x00400000U, 0x00000000U), F2(0x00400000U, 0x00000000U)),
            anyNaNX: true,
            anyNaNY: true);

    [Fact]
    public void C38FtzCdivfFlushesDenormalResult() =>
        AssertFloat2(0x00000000U, 0x00000000U, CudaFloatFtz.cuCdivf(F2(0x00800000U, 0x00000000U), F2(0x40000000U, 0x00000000U)));

    [Fact]
    public void C39FtzCabsfCallsFlushingHypotf() =>
        AssertSingle(0x00000000U, CudaFloatFtz.cuCabsf(F2(0x00000003U, 0x00000004U)));

    [Fact]
    public void C40FtzCsubfFlushesDenormalInput() =>
        AssertFloat2(0x00000000U, 0x00000000U, CudaFloatFtz.cuCsubf(F2(0x00000001U, 0x00000000U), F2(0x00000000U, 0x00000000U)));

    [Fact]
    public void C41FtzDoubleToFloatFlushesDenormalResults() =>
        AssertFloat2(0x00000000U, 0x80000000U, CudaFloatFtz.cuComplexDoubleToFloat(D2(0x37d0000000000000UL, 0xb7d0000000000000UL)));

    [Fact]
    public void C42FtzFloatToDoubleFlushesDenormalInputs() =>
        AssertDouble2(0x0000000000000000UL, 0x8000000000000000UL, CudaFloatFtz.cuComplexFloatToDouble(F2(0x00000001U, 0x80000001U)));

    private static float2 F2(uint x, uint y) =>
        new() { x = BitConverter.UInt32BitsToSingle(x), y = BitConverter.UInt32BitsToSingle(y) };

    private static double2 D2(ulong x, ulong y) =>
        new() { x = BitConverter.UInt64BitsToDouble(x), y = BitConverter.UInt64BitsToDouble(y) };

    private static void AssertSingle(uint expected, float actual) =>
        Assert.Equal(expected, BitConverter.SingleToUInt32Bits(actual));

    private static void AssertDouble(ulong expected, double actual) =>
        Assert.Equal(expected, BitConverter.DoubleToUInt64Bits(actual));

    private static void AssertFloat2(uint expectedX, uint expectedY, float2 actual, bool anyNaNX = false, bool anyNaNY = false)
    {
        if (anyNaNX)
        {
            Assert.True(float.IsNaN(actual.x), $"Expected NaN for x, got 0x{BitConverter.SingleToUInt32Bits(actual.x):x8}");
        }
        else
        {
            Assert.Equal(expectedX, BitConverter.SingleToUInt32Bits(actual.x));
        }

        if (anyNaNY)
        {
            Assert.True(float.IsNaN(actual.y), $"Expected NaN for y, got 0x{BitConverter.SingleToUInt32Bits(actual.y):x8}");
        }
        else
        {
            Assert.Equal(expectedY, BitConverter.SingleToUInt32Bits(actual.y));
        }
    }

    private static void AssertDouble2(ulong expectedX, ulong expectedY, double2 actual)
    {
        Assert.Equal(expectedX, BitConverter.DoubleToUInt64Bits(actual.x));
        Assert.Equal(expectedY, BitConverter.DoubleToUInt64Bits(actual.y));
    }
}
