using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class WarpMatrixMultiplyTests
{
    [Fact]
    public void RowsM1ToM6VerifySByteAndByte16x16x16Products()
    {
        var aSigned = new sbyte[256];
        var bSigned = new sbyte[256];
        var aUnsigned = new byte[256];
        var bUnsigned = new byte[256];
        var cData = new int[256];
        for (var i = 0; i < 16; i++)
        {
            for (var k = 0; k < 16; k++)
            {
                var av = (sbyte)(((2 * i) + k) % 5 - 2);
                var bv = (sbyte)(((3 * k) + i) % 7 - 3);
                aSigned[(i * 16) + k] = av;
                aUnsigned[(i * 16) + k] = unchecked((byte)av);
                // Store B[k, j] at index (k * 16 + j).
                bSigned[(k * 16) + i] = bv;
                bUnsigned[(k * 16) + i] = unchecked((byte)bv);
                cData[(i * 16) + k] = (16 * i) + k;
            }
        }

        var dSigned = new int[256];
        var dUnsigned = new int[256];
        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, sbyte, wmma.row_major> sa = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, sbyte, wmma.row_major> sb = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, int, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref sa, ref aSigned[0], 16);
            wmma.load_matrix_sync(ref sb, ref bSigned[0], 16);
            wmma.load_matrix_sync(ref c, ref cData[0], 16, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in sa, in sb, in c);
            wmma.store_matrix_sync(ref dSigned[0], in d, 16, wmma.layout_t.mem_row_major);

            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, byte, wmma.row_major> ua = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, byte, wmma.row_major> ub = default;
            wmma.load_matrix_sync(ref ua, ref aUnsigned[0], 16);
            wmma.load_matrix_sync(ref ub, ref bUnsigned[0], 16);
            wmma.mma_sync(ref d, in ua, in ub, in c);
            wmma.store_matrix_sync(ref dUnsigned[0], in d, 16, wmma.layout_t.mem_row_major);
        });

        Assert.Equal(13, dSigned[0]);
        Assert.Equal(-2, dSigned[1]);
        Assert.Equal(13, dSigned[16]);
        Assert.Equal(118, dSigned[(7 * 16) + 9]);
        Assert.Equal(252, dSigned[(15 * 16) + 15]);
        Assert.Equal(195085, dUnsigned[0]);
    }

    [Fact]
    public void RowsS1ToS3VerifyInt32SaturationAndWrapping()
    {
        var aPos = Enumerable.Repeat((sbyte)1, 256).ToArray();
        var bPos = Enumerable.Repeat((sbyte)0, 256).ToArray();
        bPos[0] = 1;
        var cMax = Enumerable.Repeat(int.MaxValue, 256).ToArray();
        var dSat1 = new int[256];
        var dWrap1 = new int[256];

        var aNeg = Enumerable.Repeat((sbyte)-128, 256).ToArray();
        var bNeg = Enumerable.Repeat((sbyte)127, 256).ToArray();
        var cNeg = Enumerable.Repeat(-2147483640, 256).ToArray();
        var dSat3 = new int[256];
        var dWrap3 = new int[256];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, sbyte, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, sbyte, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, int, wmma.no_layout> d = default;

            wmma.load_matrix_sync(ref a, ref aPos[0], 16);
            wmma.load_matrix_sync(ref b, ref bPos[0], 16);
            wmma.load_matrix_sync(ref c, ref cMax[0], 16, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in a, in b, in c, satf: true);
            wmma.store_matrix_sync(ref dSat1[0], in d, 16, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in a, in b, in c, satf: false);
            wmma.store_matrix_sync(ref dWrap1[0], in d, 16, wmma.layout_t.mem_row_major);

            wmma.load_matrix_sync(ref a, ref aNeg[0], 16);
            wmma.load_matrix_sync(ref b, ref bNeg[0], 16);
            wmma.load_matrix_sync(ref c, ref cNeg[0], 16, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in a, in b, in c, satf: true);
            wmma.store_matrix_sync(ref dSat3[0], in d, 16, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in a, in b, in c, satf: false);
            wmma.store_matrix_sync(ref dWrap3[0], in d, 16, wmma.layout_t.mem_row_major);
        });

        Assert.Equal(int.MaxValue, dSat1[0]);
        Assert.Equal(int.MinValue, dWrap1[0]);
        Assert.Equal(int.MinValue, dSat3[0]);
        Assert.Equal(2147223560, dWrap3[0]);
    }

    [Fact]
    public void RowsH1ToH3AndH8ToH10VerifyExactFloatAccumulation()
    {
        var ones = Enumerable.Repeat(Half.One, 256).ToArray();
        var aCancel = new Half[256];
        var bCancel = new Half[256];
        aCancel[0] = Half.One;
        aCancel[1] = (Half)65504.0f;
        aCancel[2] = (Half)65504.0f;
        bCancel[0] = Half.One;
        bCancel[16] = (Half)65504.0f;
        bCancel[32] = (Half)(-65504.0f);

        var bSingleOne = new Half[256];
        bSingleOne[0] = Half.One;
        var aNan = new Half[256];
        aNan[0] = Half.NaN;
        var aNegZero = Enumerable.Repeat(Half.NegativeZero, 256).ToArray();
        var aNegInf = new Half[256];
        aNegInf[0] = Half.NegativeInfinity;

        Assert.Equal(0x4B800008U, RunHalfToFloat(ones, ones, 16777216.0f, satf: false)[0]);
        Assert.Equal(0x3F800000U, RunHalfToFloat(aCancel, bCancel, 0.0f, satf: false)[0]);
        Assert.Equal(0x4B800000U, RunHalfToFloat(ones, bSingleOne, 16777216.0f, satf: false)[0]);

        var h8 = RunHalfToFloat(aNan, ones, 1.0f, satf: true);
        foreach (var value in h8.Take(16))
        {
            Assert.Equal(0x00000000U, value);
        }

        Assert.Equal(0x80000000U, RunHalfToFloat(aNegZero, ones, -0.0f, satf: false)[0]);
        Assert.True(float.IsNaN(BitConverter.UInt32BitsToSingle(RunHalfToFloat(aNegInf, ones, float.PositiveInfinity, satf: false)[0])));
        Assert.Equal(0x00000000U, RunHalfToFloat(aNegInf, ones, float.PositiveInfinity, satf: true)[0]);
        Assert.Equal(0xFF7FFFFFU, RunHalfToFloat(aNegInf, ones, 0.0f, satf: true)[0]);

        var aInf = new Half[256];
        var bZero = new Half[256];
        aInf[0] = Half.PositiveInfinity;
        Assert.True(float.IsNaN(BitConverter.UInt32BitsToSingle(RunHalfToFloat(aInf, bZero, 0.0f, satf: false)[0])));
        Assert.Equal(0x00000000U, RunHalfToFloat(aInf, bZero, 0.0f, satf: true)[0]);

        // Subnormal Half product (2^-24 * 2^-24 = 2^-48) is kept exactly in float accumulator.
        var aSub = new Half[256];
        var bSub = new Half[256];
        aSub[0] = BitConverter.UInt16BitsToHalf(0x0001);
        bSub[0] = BitConverter.UInt16BitsToHalf(0x0001);
        Assert.Equal(0x27800000U, RunHalfToFloat(aSub, bSub, 0.0f, satf: false)[0]);
    }

    [Fact]
    public void RowsH4ToH7VerifyExactHalfAccumulationAndSatf()
    {
        var ones = Enumerable.Repeat(Half.One, 256).ToArray();
        var aSmall = Enumerable.Repeat((Half)(1.0f / 64.0f), 256).ToArray();
        var bSmall = Enumerable.Repeat((Half)(1.0f / 64.0f), 256).ToArray();

        var aCancel = new Half[256];
        var bCancel = new Half[256];
        aCancel[0] = (Half)200.0f;
        aCancel[1] = (Half)(-200.0f);
        aCancel[2] = Half.One;
        bCancel[0] = (Half)400.0f;
        bCancel[16] = (Half)400.0f;
        bCancel[32] = (Half)3.0f;

        var aMax = new Half[256];
        var bOne = new Half[256];
        aMax[0] = (Half)65504.0f;
        bOne[0] = Half.One;

        Assert.Equal((ushort)0x6808, RunHalfToHalf(ones, ones, (Half)2048.0f, satf: false)[0]);
        Assert.Equal((ushort)0x3C04, RunHalfToHalf(aSmall, bSmall, Half.One, satf: false)[0]);
        Assert.Equal((ushort)0x4200, RunHalfToHalf(aCancel, bCancel, Half.Zero, satf: false)[0]);
        Assert.Equal((ushort)0x7BFF, RunHalfToHalf(aMax, bOne, (Half)65504.0f, satf: true)[0]);
        Assert.Equal((ushort)0x7C00, RunHalfToHalf(aMax, bOne, (Half)65504.0f, satf: false)[0]);
        var bNegOne = new Half[256];
        bNegOne[0] = (Half)(-1.0f);
        Assert.Equal((ushort)0xFBFF, RunHalfToHalf(aMax, bNegOne, (Half)(-65504.0f), satf: true)[0]);
    }

    [Fact]
    public void RowD1AndExtremeCancellationVerifyExactDoubleAccumulation()
    {
        var aData = new double[8 * 4];
        var bData = new double[4 * 8];
        var cData = Enumerable.Repeat(1.0, 64).ToArray();
        aData[0] = BitConverter.UInt64BitsToDouble(0x3CA0000000000000UL); // 2^-53
        aData[1] = BitConverter.UInt64BitsToDouble(0x3960000000000000UL); // 2^-105
        bData[0] = 1.0;
        bData[8] = 1.0;

        var d1 = RunDouble(aData, bData, cData, satf: false);
        Assert.Equal(0x3FF0000000000001UL, BitConverter.DoubleToUInt64Bits(d1[0]));

        // 2^1023 + (-2^1023) + 1 + 2^-53 + 2^-1074 cancels cleanly to 1 + 2^-53 + 2^-1074.
        var aCancel = new double[8 * 4];
        var bCancel = new double[4 * 8];
        var big = BitConverter.UInt64BitsToDouble(0x7FE0000000000000UL);
        aCancel[0] = big;
        aCancel[1] = 1.0;
        aCancel[2] = BitConverter.UInt64BitsToDouble(0x3CA0000000000000UL);
        aCancel[3] = double.Epsilon;
        bCancel[0] = -1.0;
        bCancel[8] = 1.0;
        bCancel[16] = 1.0;
        bCancel[24] = 1.0;
        var cBig = Enumerable.Repeat(big, 64).ToArray();
        var dCancel = RunDouble(aCancel, bCancel, cBig, satf: false);
        Assert.Equal(0x3FF0000000000001UL, BitConverter.DoubleToUInt64Bits(dCancel[0]));

        // satf on double +inf, -inf, and NaN.
        aCancel[0] = double.PositiveInfinity;
        bCancel[0] = 1.0;
        Assert.Equal(double.MaxValue, RunDouble(aCancel, bCancel, cData, satf: true)[0]);
        bCancel[0] = -1.0;
        Assert.Equal(-double.MaxValue, RunDouble(aCancel, bCancel, cData, satf: true)[0]);
        bCancel[0] = 0.0;
        Assert.Equal(0UL, BitConverter.DoubleToUInt64Bits(RunDouble(aCancel, bCancel, cData, satf: true)[0]));
    }

    [Fact]
    public void RowU1VerifiesU4AndS4PackingAndSignedness()
    {
        var aU4 = new uint[32];
        var bU4 = new uint[32];
        var aS4 = new int[32];
        var bS4 = new int[32];
        aU4[0] = 0x87654321U;
        bU4[0] = 0x11111111U;
        aS4[0] = unchecked((int)0x87654321U);
        bS4[0] = 0x11111111;
        var cZero = new int[64];
        var dU4 = new int[64];
        var dS4 = new int[64];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major> ua = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k32, wmma.precision_u4, wmma.col_major> ub = default;
            wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_s4, wmma.row_major> sa = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k32, wmma.precision_s4, wmma.col_major> sb = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k32, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k32, int, wmma.no_layout> d = default;

            wmma.load_matrix_sync(ref c, ref cZero[0], 8, wmma.layout_t.mem_row_major);
            wmma.load_matrix_sync(ref ua, ref aU4[0], 32);
            wmma.load_matrix_sync(ref ub, ref bU4[0], 32);
            wmma.mma_sync(ref d, in ua, in ub, in c);
            wmma.store_matrix_sync(ref dU4[0], in d, 8, wmma.layout_t.mem_row_major);

            wmma.load_matrix_sync(ref sa, ref aS4[0], 32);
            wmma.load_matrix_sync(ref sb, ref bS4[0], 32);
            wmma.mma_sync(ref d, in sa, in sb, in c);
            wmma.store_matrix_sync(ref dS4[0], in d, 8, wmma.layout_t.mem_row_major);
        });

        Assert.Equal(36, dU4[0]);
        Assert.Equal(20, dS4[0]);
    }

    [Fact]
    public void RowB1VerifiesBinaryAndAndXorPopc()
    {
        var aWords = new uint[32];
        var bWords = new uint[32];
        aWords[0] = 0xFU;
        aWords[3] = 0x80000000U;
        bWords[0] = 3U;
        bWords[3] = 0xFFFFFFFFU;
        var cData = Enumerable.Repeat(5, 64).ToArray();
        var dAnd = new int[64];
        var dXor = new int[64];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k128, wmma.precision_b1, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k128, wmma.precision_b1, wmma.col_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k128, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k128, int, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aWords[0], 128);
            wmma.load_matrix_sync(ref b, ref bWords[0], 128);
            wmma.load_matrix_sync(ref c, ref cData[0], 8, wmma.layout_t.mem_row_major);
            wmma.bmma_sync(ref d, in a, in b, in c, wmma.bmmaBitOp.bmmaBitOpAND);
            wmma.store_matrix_sync(ref dAnd[0], in d, 8, wmma.layout_t.mem_row_major);
            wmma.bmma_sync(ref d, in a, in b, in c, wmma.bmmaBitOp.bmmaBitOpXOR);
            wmma.store_matrix_sync(ref dXor[0], in d, 8, wmma.layout_t.mem_row_major);
        });

        Assert.Equal(8, dAnd[0]);
        Assert.Equal(38, dXor[0]);
    }

    [Fact]
    public void RowT1VerifiesFloatToTf32Rounding()
    {
        Assert.Equal(0x3F800000U, BitConverter.SingleToUInt32Bits(__float_to_tf32(BitConverter.UInt32BitsToSingle(0x3F801000U))));
        Assert.Equal(0x3F804000U, BitConverter.SingleToUInt32Bits(__float_to_tf32(BitConverter.UInt32BitsToSingle(0x3F803000U))));
        Assert.Equal(0x3F802000U, BitConverter.SingleToUInt32Bits(__float_to_tf32(BitConverter.UInt32BitsToSingle(0x3F801001U))));
        Assert.Equal(0x7F800000U, BitConverter.SingleToUInt32Bits(__float_to_tf32(BitConverter.UInt32BitsToSingle(0x7F7FFFFFU))));
    }

    [Fact]
    public void All16x16x16CombinationsMatchTripleLoop()
    {
        VerifyHalfFloat<wmma.m16n16k16>(16, 16, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyHalfFloat<wmma.m32n8k16>(32, 8, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyHalfFloat<wmma.m8n32k16>(8, 32, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyHalfHalf<wmma.m16n16k16>(16, 16, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyHalfHalf<wmma.m32n8k16>(32, 8, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyHalfHalf<wmma.m8n32k16>(8, 32, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyBFloat16Float<wmma.m16n16k16>(16, 16, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyBFloat16Float<wmma.m32n8k16>(32, 8, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyBFloat16Float<wmma.m8n32k16>(8, 32, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyByteInt<wmma.m16n16k16>(16, 16, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyByteInt<wmma.m32n8k16>(32, 8, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifyByteInt<wmma.m8n32k16>(8, 32, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifySByteInt<wmma.m16n16k16>(16, 16, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifySByteInt<wmma.m32n8k16>(32, 8, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
        VerifySByteInt<wmma.m8n32k16>(8, 32, 16, static (ref d, ref readonly a, ref readonly b, ref readonly c) => wmma.mma_sync(ref d, in a, in b, in c));
    }

    [Fact]
    public void Tf32DoubleNibbleAndBinaryCombinationsMatchTripleLoop()
    {
        VerifyTf32();
        VerifyDoubleSmall();
        VerifyPackedSmall();
    }

    [Fact]
    public void AliasingDuplicateSlotSmallestIndexAndDisagreementRulesHold()
    {
        var aData = Enumerable.Range(0, 256).Select(i => (Half)(i == 0 ? 2 : 0)).ToArray();
        var bData = Enumerable.Range(0, 256).Select(i => (Half)(i == 0 ? 3 : 0)).ToArray();
        var cData = Enumerable.Repeat(1.0f, 256).ToArray();
        var dOut = new float[256];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> c = default;
            wmma.load_matrix_sync(ref a, ref aData[0], 16);
            wmma.load_matrix_sync(ref b, ref bData[0], 16);
            wmma.load_matrix_sync(ref c, ref cData[0], 16, wmma.layout_t.mem_row_major);
            // Slot 8 of lane 0 duplicates (0, 0); mma_sync must use slot 0 (smallest t*32+L).
            if (threadIdx.x == 0)
            {
                a.x[8] = (Half)999.0f;
            }

            // D aliases C.
            wmma.mma_sync(ref c, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in c, 16, wmma.layout_t.mem_row_major);
        });

        Assert.Equal(7.0f, dOut[0]);

        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> c = default;
            wmma.mma_sync(ref c, in a, in b, in c, satf: threadIdx.x == 0);
        }));

        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k128, wmma.precision_b1, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k128, wmma.precision_b1, wmma.col_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k128, int, wmma.no_layout> c = default;
            var op = threadIdx.x == 0 ? wmma.bmmaBitOp.bmmaBitOpAND : wmma.bmmaBitOp.bmmaBitOpXOR;
            wmma.bmma_sync(ref c, in a, in b, in c, op);
        }));

        Assert.Throws<InvalidOperationException>(() => launch(1, 16, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> c = default;
            wmma.mma_sync(ref c, in a, in b, in c);
        }));
    }

    private static uint[] RunHalfToFloat(Half[] aData, Half[] bData, float cValue, bool satf)
    {
        var dOut = new float[256];
        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], 16);
            wmma.load_matrix_sync(ref b, ref bData[0], 16);
            wmma.fill_fragment(ref c, cValue);
            wmma.mma_sync(ref d, in a, in b, in c, satf);
            wmma.store_matrix_sync(ref dOut[0], in d, 16, wmma.layout_t.mem_row_major);
        });

        return [.. dOut.Select(BitConverter.SingleToUInt32Bits)];
    }

    private static ushort[] RunHalfToHalf(Half[] aData, Half[] bData, Half cValue, bool satf)
    {
        var dOut = new Half[256];
        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k16, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, Half, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, Half, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], 16);
            wmma.load_matrix_sync(ref b, ref bData[0], 16);
            wmma.fill_fragment(ref c, cValue);
            wmma.mma_sync(ref d, in a, in b, in c, satf);
            wmma.store_matrix_sync(ref dOut[0], in d, 16, wmma.layout_t.mem_row_major);
        });

        return [.. dOut.Select(BitConverter.HalfToUInt16Bits)];
    }

    private static double[] RunDouble(double[] aData, double[] bData, double[] cData, bool satf)
    {
        var dOut = new double[64];
        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k4, double, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k4, double, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k4, double, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k4, double, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], 4);
            wmma.load_matrix_sync(ref b, ref bData[0], 8);
            wmma.load_matrix_sync(ref c, ref cData[0], 8, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in a, in b, in c, satf);
            wmma.store_matrix_sync(ref dOut[0], in d, 8, wmma.layout_t.mem_row_major);
        });

        return dOut;
    }

    private delegate void MmaOp<TShape, TA, TB, TAcc>(
        ref wmma.fragment<wmma.accumulator, TShape, TAcc, wmma.no_layout> d,
        ref readonly wmma.fragment<wmma.matrix_a, TShape, TA, wmma.row_major> a,
        ref readonly wmma.fragment<wmma.matrix_b, TShape, TB, wmma.row_major> b,
        ref readonly wmma.fragment<wmma.accumulator, TShape, TAcc, wmma.no_layout> c)
        where TShape : struct
        where TA : unmanaged
        where TB : unmanaged
        where TAcc : unmanaged;

    private static void VerifyHalfFloat<TShape>(int m, int n, int k, MmaOp<TShape, Half, Half, float> op)
        where TShape : struct
    {
        var aVals = MakeSmallSigned(m * k, 3);
        var bVals = MakeSmallSigned(k * n, 5);
        var cVals = MakeSmallSigned(m * n, 7);
        var aData = aVals.Select(v => (Half)v).ToArray();
        var bData = bVals.Select(v => (Half)v).ToArray();
        var cData = cVals.Select(v => (float)v).ToArray();
        var dOut = new float[m * n];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, TShape, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, TShape, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, TShape, float, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, TShape, float, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], (uint)k);
            wmma.load_matrix_sync(ref b, ref bData[0], (uint)n);
            wmma.load_matrix_sync(ref c, ref cData[0], (uint)n, wmma.layout_t.mem_row_major);
            op(ref d, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in d, (uint)n, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(m, n, k, aVals, bVals, cVals, dOut.Select(v => (int)v).ToArray());
    }

    private static void VerifyHalfHalf<TShape>(int m, int n, int k, MmaOp<TShape, Half, Half, Half> op)
        where TShape : struct
    {
        var aVals = MakeSmallSigned(m * k, 3);
        var bVals = MakeSmallSigned(k * n, 5);
        var cVals = MakeSmallSigned(m * n, 7);
        var aData = aVals.Select(v => (Half)v).ToArray();
        var bData = bVals.Select(v => (Half)v).ToArray();
        var cData = cVals.Select(v => (Half)v).ToArray();
        var dOut = new Half[m * n];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, TShape, Half, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, TShape, Half, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, TShape, Half, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, TShape, Half, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], (uint)k);
            wmma.load_matrix_sync(ref b, ref bData[0], (uint)n);
            wmma.load_matrix_sync(ref c, ref cData[0], (uint)n, wmma.layout_t.mem_row_major);
            op(ref d, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in d, (uint)n, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(m, n, k, aVals, bVals, cVals, dOut.Select(v => (int)(float)v).ToArray());
    }

    private static void VerifyBFloat16Float<TShape>(int m, int n, int k, MmaOp<TShape, BFloat16, BFloat16, float> op)
        where TShape : struct
    {
        var aVals = MakeSmallSigned(m * k, 3);
        var bVals = MakeSmallSigned(k * n, 5);
        var cVals = MakeSmallSigned(m * n, 7);
        var aData = aVals.Select(v => (BFloat16)v).ToArray();
        var bData = bVals.Select(v => (BFloat16)v).ToArray();
        var cData = cVals.Select(v => (float)v).ToArray();
        var dOut = new float[m * n];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, TShape, BFloat16, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, TShape, BFloat16, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, TShape, float, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, TShape, float, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], (uint)k);
            wmma.load_matrix_sync(ref b, ref bData[0], (uint)n);
            wmma.load_matrix_sync(ref c, ref cData[0], (uint)n, wmma.layout_t.mem_row_major);
            op(ref d, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in d, (uint)n, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(m, n, k, aVals, bVals, cVals, dOut.Select(v => (int)v).ToArray());
    }

    private static void VerifyByteInt<TShape>(int m, int n, int k, MmaOp<TShape, byte, byte, int> op)
        where TShape : struct
    {
        var aVals = Enumerable.Range(0, m * k).Select(i => i % 4).ToArray();
        var bVals = Enumerable.Range(0, k * n).Select(i => ((i * 3) + 1) % 4).ToArray();
        var cVals = MakeSmallSigned(m * n, 7);
        var aData = aVals.Select(v => (byte)v).ToArray();
        var bLdm = Math.Max(16, n);
        var bData = new byte[k * bLdm];
        for (var r = 0; r < k; r++)
        {
            for (var col = 0; col < n; col++)
            {
                bData[(r * bLdm) + col] = (byte)bVals[(r * n) + col];
            }
        }

        var dOut = new int[m * n];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, TShape, byte, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, TShape, byte, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, TShape, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, TShape, int, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], (uint)k);
            wmma.load_matrix_sync(ref b, ref bData[0], (uint)bLdm);
            wmma.load_matrix_sync(ref c, ref cVals[0], (uint)n, wmma.layout_t.mem_row_major);
            op(ref d, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in d, (uint)n, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(m, n, k, aVals, bVals, cVals, dOut);
    }

    private static void VerifySByteInt<TShape>(int m, int n, int k, MmaOp<TShape, sbyte, sbyte, int> op)
        where TShape : struct
    {
        var aVals = MakeSmallSigned(m * k, 3);
        var bVals = MakeSmallSigned(k * n, 5);
        var cVals = MakeSmallSigned(m * n, 7);
        var aData = aVals.Select(v => (sbyte)v).ToArray();
        var bLdm = Math.Max(16, n);
        var bData = new sbyte[k * bLdm];
        for (var r = 0; r < k; r++)
        {
            for (var col = 0; col < n; col++)
            {
                bData[(r * bLdm) + col] = (sbyte)bVals[(r * n) + col];
            }
        }

        var dOut = new int[m * n];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, TShape, sbyte, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, TShape, sbyte, wmma.row_major> b = default;
            wmma.fragment<wmma.accumulator, TShape, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, TShape, int, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], (uint)k);
            wmma.load_matrix_sync(ref b, ref bData[0], (uint)bLdm);
            wmma.load_matrix_sync(ref c, ref cVals[0], (uint)n, wmma.layout_t.mem_row_major);
            op(ref d, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in d, (uint)n, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(m, n, k, aVals, bVals, cVals, dOut);
    }

    private static void VerifyTf32()
    {
        const int M = 16;
        const int N = 16;
        const int K = 8;
        var aVals = MakeSmallSigned(M * K, 3);
        var bVals = MakeSmallSigned(K * N, 5);
        var cVals = MakeSmallSigned(M * N, 7);
        var aData = aVals.Select(v => (float)v).ToArray();
        var bData = bVals.Select(v => (float)v).ToArray();
        var bCol = Transpose(bData, K, N);
        var cData = cVals.Select(v => (float)v).ToArray();
        var dOut = new float[M * N];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k8, wmma.precision_tf32, wmma.row_major> a = default;
            wmma.fragment<wmma.matrix_b, wmma.m16n16k8, wmma.precision_tf32, wmma.col_major> b = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k8, float, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m16n16k8, float, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref a, ref aData[0], K);
            wmma.load_matrix_sync(ref b, ref bCol[0], K);
            wmma.load_matrix_sync(ref c, ref cData[0], N, wmma.layout_t.mem_row_major);
            wmma.mma_sync(ref d, in a, in b, in c);
            wmma.store_matrix_sync(ref dOut[0], in d, N, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(M, N, K, aVals, bVals, cVals, dOut.Select(v => (int)v).ToArray());
    }

    private static void VerifyDoubleSmall()
    {
        const int M = 8;
        const int N = 8;
        const int K = 4;
        var aVals = MakeSmallSigned(M * K, 3);
        var bVals = MakeSmallSigned(K * N, 5);
        var cVals = MakeSmallSigned(M * N, 7);
        var dOut = RunDouble(
            aVals.Select(v => (double)v).ToArray(),
            bVals.Select(v => (double)v).ToArray(),
            cVals.Select(v => (double)v).ToArray(),
            satf: false);

        AssertTripleLoop(M, N, K, aVals, bVals, cVals, dOut.Select(v => (int)v).ToArray());
    }

    private static void VerifyPackedSmall()
    {
        const int M = 8;
        const int N = 8;
        const int K = 32;
        var aU = Enumerable.Range(0, M * K).Select(i => i % 4).ToArray();
        var bU = Enumerable.Range(0, K * N).Select(i => (i + 1) % 4).ToArray();
        var aS = MakeSmallSigned(M * K, 3);
        var bS = MakeSmallSigned(K * N, 5);
        var cVals = MakeSmallSigned(M * N, 7);
        var aUWords = PackNibblesRowMajor(aU, M, K);
        var bUWords = PackNibblesColMajor(bU, K, N);
        var aSWords = PackNibblesRowMajor(aS, M, K).Select(w => unchecked((int)w)).ToArray();
        var bSWords = PackNibblesColMajor(bS, K, N).Select(w => unchecked((int)w)).ToArray();
        var dU = new int[M * N];
        var dS = new int[M * N];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major> ua = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k32, wmma.precision_u4, wmma.col_major> ub = default;
            wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_s4, wmma.row_major> sa = default;
            wmma.fragment<wmma.matrix_b, wmma.m8n8k32, wmma.precision_s4, wmma.col_major> sb = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k32, int, wmma.no_layout> c = default;
            wmma.fragment<wmma.accumulator, wmma.m8n8k32, int, wmma.no_layout> d = default;
            wmma.load_matrix_sync(ref c, ref cVals[0], N, wmma.layout_t.mem_row_major);
            wmma.load_matrix_sync(ref ua, ref aUWords[0], K);
            wmma.load_matrix_sync(ref ub, ref bUWords[0], K);
            wmma.mma_sync(ref d, in ua, in ub, in c);
            wmma.store_matrix_sync(ref dU[0], in d, N, wmma.layout_t.mem_row_major);
            wmma.load_matrix_sync(ref sa, ref aSWords[0], K);
            wmma.load_matrix_sync(ref sb, ref bSWords[0], K);
            wmma.mma_sync(ref d, in sa, in sb, in c);
            wmma.store_matrix_sync(ref dS[0], in d, N, wmma.layout_t.mem_row_major);
        });

        AssertTripleLoop(M, N, K, aU, bU, cVals, dU);
        AssertTripleLoop(M, N, K, aS, bS, cVals, dS);
    }

    private static uint[] PackNibblesRowMajor(int[] values, int rows, int cols)
    {
        var words = new uint[rows * (cols / 8)];
        for (var r = 0; r < rows; r++)
        {
            for (var c = 0; c < cols; c++)
            {
                var nibble = (uint)(values[(r * cols) + c] & 0xF);
                words[(r * (cols / 8)) + (c / 8)] |= nibble << ((c % 8) * 4);
            }
        }

        return words;
    }

    private static uint[] PackNibblesColMajor(int[] values, int rows, int cols)
    {
        var words = new uint[cols * (rows / 8)];
        for (var r = 0; r < rows; r++)
        {
            for (var c = 0; c < cols; c++)
            {
                var nibble = (uint)(values[(r * cols) + c] & 0xF);
                words[(c * (rows / 8)) + (r / 8)] |= nibble << ((r % 8) * 4);
            }
        }

        return words;
    }

    private static T[] Transpose<T>(T[] values, int rows, int cols)
    {
        var result = new T[rows * cols];
        for (var r = 0; r < rows; r++)
        {
            for (var c = 0; c < cols; c++)
            {
                result[(c * rows) + r] = values[(r * cols) + c];
            }
        }

        return result;
    }

    private static int[] MakeSmallSigned(int count, int step) =>
        [.. Enumerable.Range(0, count).Select(i => (((i * step) + 1) % 7) - 3)];

    private static void AssertTripleLoop(int m, int n, int k, int[] a, int[] b, int[] c, int[] actual)
    {
        for (var i = 0; i < m; i++)
        {
            for (var j = 0; j < n; j++)
            {
                var expected = c[(i * n) + j];
                for (var p = 0; p < k; p++)
                {
                    expected += a[(i * k) + p] * b[(p * n) + j];
                }

                Assert.Equal(expected, actual[(i * n) + j]);
            }
        }
    }


}
