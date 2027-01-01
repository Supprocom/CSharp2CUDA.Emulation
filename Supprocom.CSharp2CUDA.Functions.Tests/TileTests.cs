using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class TileTests
{
    [CutileHint(90, NumCtaInCga = 4, Occupancy = 2, NumWorkerWarpsPerCta = 8, Latency = 3, AllowTma = false)]
    private static void HintedKernel()
    {
    }

    [Fact]
    public void RowK1TransposeSwapsAxes()
    {
        var a = ct.iota<int, shape<_2, _4>>();
        var t = ct.transpose<int, shape<_2, _4>, shape<_4, _2>>(a);
        Assert.Equal([0, 4, 1, 5, 2, 6, 3, 7], ToArray(t));
    }

    [Fact]
    public void RowK2SumAxis1KeepsUnitAxis()
    {
        var a = ct.iota<int, shape<_2, _4>>();
        var s = ct.sum<int, shape<_2, _4>, shape<_2, _1>>(a, 1);
        Assert.Equal([6, 22], ToArray(s));
    }

    [Fact]
    public void RowK3PermuteReordersAxes()
    {
        var a = ct.iota<int, shape<_2, _2, _2>>();
        var p = ct.permute<int, shape<_2, _2, _2>, shape<_2, _2, _2>>(a, 2, 0, 1);
        Assert.Equal([0, 2, 4, 6, 1, 3, 5, 7], ToArray(p));
    }

    [Fact]
    public void RowK4SelectChoosesByPredicate()
    {
        var idx = ct.iota<int, shape<_4>>();
        var mask = idx < 2;
        var res = ct.select(mask, ct.full<int, shape<_4>>(1), ct.full<int, shape<_4>>(-1));
        Assert.Equal([1, 1, -1, -1], ToArray(res));
    }

    [Fact]
    public void RowK5DivisionAndModSemantics()
    {
        var neg7 = ct.full<int, shape<_1>>(-7);
        var two = ct.full<int, shape<_1>>(2);
        Assert.Equal(-4, ct.floordiv(neg7, two)[0]);
        Assert.Equal(-3, ct.ceildiv(neg7, two)[0]);
        Assert.Equal(-1, ct.remainder(neg7, two)[0]);
        Assert.Equal(-3, ct.div(neg7, two)[0]);
    }

    [Fact]
    public void RowK6BroadcastTrailingDimensions()
    {
        var a = ct.iota<int, shape<_8, _2>>();
        var b = ct.iota<int, shape<_4, _1, _2>>();
        var z = ct.add<int, shape<_8, _2>, shape<_4, _1, _2>, shape<_4, _8, _2>>(a, b);
        Assert.Equal(2, z[(1 * 16) + 0]);
        Assert.Equal(22, z[(3 * 16) + (7 * 2) + 1]);
        for (var i = 0; i < 4; i++)
        {
            for (var j = 0; j < 8; j++)
            {
                for (var k = 0; k < 2; k++)
                {
                    Assert.Equal(2 * (i + j + k), z[(i * 16) + (j * 2) + k]);
                }
            }
        }
    }

    [Fact]
    public void RowK7MmaComputesMatrixProductPlusAccumulator()
    {
        var a = new tile<int, shape<_2, _2>>([1, 2, 3, 4]);
        var b = new tile<int, shape<_2, _2>>([5, 6, 7, 8]);
        var acc = ct.zeros<int, shape<_2, _2>>();
        var d = ct.mma<int, int, shape<_2, _2>, shape<_2, _2>, shape<_2, _2>>(a, b, acc);
        Assert.Equal([19, 22, 43, 50], ToArray(d));
    }

    [Fact]
    public void RowK8LaunchTileRunsXFastestAndReportsGrid()
    {
        var outArr = new int[6];
        dim3 seenGrid = default;
        ct.launchTile(new dim3(3, 2), () =>
        {
            var id = ct.bid();
            seenGrid = ct.num_blocks();
            outArr[id.x + (3 * id.y)] = (int)(id.x + (3 * id.y));
        });
        Assert.Equal([0, 1, 2, 3, 4, 5], outArr);
        Assert.Equal(new dim3(3, 2, 1), seenGrid);
    }

    [Fact]
    public void RowK9TilesAreImmutableValues()
    {
        var a = ct.iota<int, shape<_4>>();
        var b = a;
        b = b + 1;
        Assert.Equal([0, 1, 2, 3], ToArray(a));
        Assert.Equal([1, 2, 3, 4], ToArray(b));
    }

    [Fact]
    public void LaunchValidationAndOutsideBidThrow()
    {
        Assert.Throws<InvalidOperationException>(() => ct.bid());
        Assert.Throws<InvalidOperationException>(() => ct.num_blocks());
        Assert.Throws<ArgumentException>(() => ct.launchTile(new dim3(0, 1, 1), static () => { }));
        Assert.Throws<ArgumentException>(() => ct.launchTile(new dim3(1, 0, 1), static () => { }));
        Assert.Throws<ArgumentException>(() => ct.launchTile(new dim3(1, 1, 0), static () => { }));
    }

    [Fact]
    public void BroadcastMismatchAndDivisionEdgeCases()
    {
        var a = ct.iota<int, shape<_2, _4>>();
        var b = ct.iota<int, shape<_2, _2>>();
        Assert.Throws<ArgumentException>(() => ct.add<int, shape<_2, _4>, shape<_2, _2>, shape<_2, _4>>(a, b));
        Assert.Throws<ArgumentException>(() => ct.sub<int, shape<_2, _4>, shape<_2, _4>, shape<_4, _2>>(a, a));
        Assert.Throws<ArgumentException>(() => ct.mul<int, shape<_2, _4>, shape<_2, _4>, shape<_4, _2>>(a, a));

        var zero = ct.zeros<int, shape<_1>>();
        var one = ct.ones<int, shape<_1>>();
        Assert.Throws<DivideByZeroException>(() => ct.div(one, zero));
        Assert.Throws<DivideByZeroException>(() => ct.floordiv(one, zero));
        Assert.Throws<DivideByZeroException>(() => ct.ceildiv(one, zero));
        Assert.Throws<DivideByZeroException>(() => ct.remainder(one, zero));

        var minVal = ct.full<int, shape<_1>>(int.MinValue);
        var negOne = ct.full<int, shape<_1>>(-1);
        Assert.Equal(int.MinValue, ct.div(minVal, negOne)[0]);
        Assert.Equal(int.MinValue, ct.floordiv(minVal, negOne)[0]);
        Assert.Equal(int.MinValue, ct.ceildiv(minVal, negOne)[0]);
        Assert.Equal(0, ct.remainder(minVal, negOne)[0]);

        var maxVal = ct.full<int, shape<_1>>(int.MaxValue);
        Assert.Equal(int.MinValue, (maxVal + 1)[0]);
        Assert.Equal(0U, (ct.full<uint, shape<_1>>(uint.MaxValue) + 1U)[0]);
    }

    [Fact]
    public void MulhiTakesEveryIntegerTypeAsUnsigned()
    {
        Assert.Equal((byte)2, MulHi<byte>(200, 3));
        Assert.Equal((sbyte)1, MulHi<sbyte>(-1, 2));
        Assert.Equal((ushort)0xFFFE, MulHi<ushort>(ushort.MaxValue, ushort.MaxValue));
        Assert.Equal((short)-2, MulHi<short>(-1, -1));
        Assert.Equal(-2, MulHi(-1, -1));
        Assert.Equal(ulong.MaxValue - 1UL, MulHi(ulong.MaxValue, ulong.MaxValue));
        Assert.Equal(-2L, MulHi(-1L, -1L));
        Assert.Throws<NotSupportedException>(() => MulHi(1.0f, 1.0f));

        static T MulHi<T>(T x, T y)
            where T : struct => ToArray(ct.mulhi(new tile<T, shape<_1>>([x]), new tile<T, shape<_1>>([y])))[0];
    }

    [Fact]
    public void ZerosAndOnesAndMulhiAndPowi()
    {
        Assert.Equal([0, 0], ToArray(ct.zeros<int, shape<_2>>()));
        Assert.Equal([1, 1], ToArray(ct.ones<int, shape<_2>>()));
        Assert.Throws<InvalidOperationException>(() => ct.zeros<Fp8E8M0, shape<_2>>());

        var ux = new tile<uint, shape<_2>>([0x80000000U, 0xFFFFFFFFU]);
        var uy = new tile<uint, shape<_2>>([4U, 2U]);
        Assert.Equal([2U, 1U], ToArray(ct.mulhi(ux, uy)));

        var sx = new tile<int, shape<_2>>([-1, 0]);
        var sy = new tile<int, shape<_2>>([2, 5]);
        Assert.Equal([1, 0], ToArray(ct.mulhi(sx, sy)));

        var baseF = new tile<float, shape<_4>>([2.0f, 3.0f, 2.0f, 5.0f]);
        var expI = new tile<int, shape<_4>>([0, 3, -3, 1]);
        Assert.Equal([1.0f, 27.0f, 0.125f, 5.0f], ToArray(ct.powi(baseF, expI)));
    }

    [Fact]
    public void OperatorsAndComparisonsWorkWithScalars()
    {
        var a = new tile<int, shape<_2>>([2, 6]);
        var b = new tile<int, shape<_2>>([1, 3]);
        Assert.Equal([3, 9], ToArray(a + b));
        Assert.Equal([12, 16], ToArray(10 + a));
        Assert.Equal([1, 3], ToArray(a - b));
        Assert.Equal([8, 4], ToArray(10 - a));
        Assert.Equal([2, 18], ToArray(a * b));
        Assert.Equal([4, 12], ToArray(2 * a));
        Assert.Equal([2, 2], ToArray(a / b));
        Assert.Equal([-2, -6], ToArray(-a));
        Assert.Equal(uint.MaxValue, (-ct.ones<uint, shape<_1>>())[0]);
        Assert.Equal([6, 2], ToArray(12 / a));
        Assert.Equal([true, false], ToArray(a <= 2));
        Assert.Equal([false, true], ToArray(a > 2));
        Assert.Equal([false, true], ToArray(a >= 6));
        Assert.Equal([true, false], ToArray(a == 2));
        Assert.Equal([false, true], ToArray(a != 2));
        Assert.Equal([false, true], ToArray(2 < a));
    }

    [Fact]
    public void MathFunctionsMatchCoreMathAndHandleClassification()
    {
        var xf = new tile<float, shape<_2>>([0.5f, 1.0f]);
        var yf = new tile<float, shape<_2>>([2.0f, 3.0f]);
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.expf(0.5f)), BitConverter.SingleToUInt32Bits(ct.exp(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.exp2f(0.5f)), BitConverter.SingleToUInt32Bits(ct.exp2(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.logf(0.5f)), BitConverter.SingleToUInt32Bits(ct.log(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.log2f(0.5f)), BitConverter.SingleToUInt32Bits(ct.log2(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(MathF.Sqrt(0.5f)), BitConverter.SingleToUInt32Bits(ct.sqrt(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.rsqrtf(0.5f)), BitConverter.SingleToUInt32Bits(ct.rsqrt(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.sinf(0.5f)), BitConverter.SingleToUInt32Bits(ct.sin(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.cosf(0.5f)), BitConverter.SingleToUInt32Bits(ct.cos(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.tanf(0.5f)), BitConverter.SingleToUInt32Bits(ct.tan(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.sinhf(0.5f)), BitConverter.SingleToUInt32Bits(ct.sinh(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.coshf(0.5f)), BitConverter.SingleToUInt32Bits(ct.cosh(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.tanhf(0.5f)), BitConverter.SingleToUInt32Bits(ct.tanh(xf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.powf(0.5f, 2.0f)), BitConverter.SingleToUInt32Bits(ct.pow(xf, yf)[0]));
        Assert.Equal(BitConverter.SingleToUInt32Bits(CudaFloat.atan2f(2.0f, 0.5f)), BitConverter.SingleToUInt32Bits(ct.atan2(yf, xf)[0]));
        Assert.Equal(-0.5f, (-xf)[0]);
        Assert.Equal(0.0f, ct.floor(xf)[0]);
        Assert.Equal(1.0f, ct.ceil(xf)[0]);

        var xd = new tile<double, shape<_1>>([0.5]);
        Assert.Equal(BitConverter.DoubleToUInt64Bits(CudaCalls.exp(0.5)), BitConverter.DoubleToUInt64Bits(ct.exp(xd)[0]));
        var xh = new tile<Half, shape<_1>>([(Half)0.5f]);
        Assert.Equal(BitConverter.HalfToUInt16Bits((Half)CudaFloat.expf(0.5f)), BitConverter.HalfToUInt16Bits(ct.exp(xh)[0]));
        var xbf = new tile<BFloat16, shape<_1>>([BFloat16.FromSingle(0.5f)]);
        Assert.Equal(BFloat16.FromSingle(CudaFloat.expf(0.5f)).Bits, ct.exp(xbf)[0].Bits);

        var special = new tile<float, shape<_4>>([1.0f, float.PositiveInfinity, float.NegativeInfinity, float.NaN]);
        Assert.Equal([false, true, true, false], ToArray(ct.isinf(special)));
        Assert.Equal([false, false, false, true], ToArray(ct.isnan(special)));
        Assert.Equal(1.0f, ct.min(special, ct.full<float, shape<_4>>(5.0f))[0]);
        Assert.Equal(5.0f, ct.min(special, ct.full<float, shape<_4>>(5.0f))[3]);
        Assert.True(float.IsNaN(ct.min(special, ct.full<float, shape<_4>>(5.0f), nan_propagation_mode.propagate_nan)[3]));
        Assert.Equal(5.0f, ct.max(special, ct.full<float, shape<_4>>(5.0f))[3]);
        Assert.True(float.IsNaN(ct.max(special, ct.full<float, shape<_4>>(5.0f), nan_propagation_mode.propagate_nan)[3]));
    }

    [Fact]
    public void SequentialSumAndMmaAndScaledMma()
    {
        var accD = new tile<double, shape<_4>>([1.0, BitConverter.UInt64BitsToDouble(0x3CA0000000000000UL), BitConverter.UInt64BitsToDouble(0x3960000000000000UL), 0.0]);
        var s = ct.sum<double, shape<_4>, shape<_1>>(accD, 0);
        Assert.Equal(0x3FF0000000000000UL, BitConverter.DoubleToUInt64Bits(s[0]));

        var terms = new tile<float, shape<_4>>([1.0f, MathF.ScaleB(1.0f, -24), MathF.ScaleB(1.0f, -48), 0.0f]);
        Assert.Equal(1.0f, ct.sum<float, shape<_4>, shape<_1>>(terms, 0)[0]);
        Assert.Equal([1.0f, 1.0f, 1.0f, 1.0f], ToArray(ct.partial_sum(terms, 0)));

        var negZero = ct.full<float, shape<_1, _2>>(-0.0f);
        var posOne = ct.full<float, shape<_2, _1>>(1.0f);
        var mmaNegZero = ct.mma<float, float, shape<_1, _2>, shape<_2, _1>, shape<_1, _1>>(negZero, posOne, ct.full<float, shape<_1, _1>>(-0.0f));
        Assert.Equal(0x80000000U, BitConverter.SingleToUInt32Bits(mmaNegZero[0]));

        var lhs = new tile<float, shape<_1, _2>>([1.0f, 2.0f]);
        var lhsScale = new tile<float, shape<_1, _1>>([2.0f]);
        var rhs = new tile<float, shape<_2, _1>>([3.0f, 4.0f]);
        var rhsScale = new tile<float, shape<_1, _1>>([0.5f]);
        var scaled = ct.scaled_mma<float, float, float, shape<_1, _2>, shape<_2, _1>, shape<_1, _1>, shape<_1, _1>, shape<_1, _1>>(
            lhs, lhsScale, rhs, rhsScale, ct.zeros<float, shape<_1, _1>>());
        Assert.Equal(11.0f, scaled[0]);
    }

    [Fact]
    public void RestrictedElementTypesRefuseArithmetic()
    {
        AssertRefusesArithmetic(new Tf32(1.0f));
        AssertRefusesArithmetic(new Fp8E4M3(1.0f));
        AssertRefusesArithmetic(new Fp8E5M2(1.0f));
        AssertRefusesArithmetic(new Fp8UE5M3(1.0f));
        AssertRefusesArithmetic(new Fp8E8M0(1.0f));
        AssertRefusesArithmetic(new Fp6E2M3(1.0f));
        AssertRefusesArithmetic(new Fp6E3M2(1.0f));
        AssertRefusesArithmetic(new Fp4E2M1(1.0f));

        // An infinity test needs a floating-point type, powi a basic one.
        var integers = ct.ones<int, shape<_1>>();
        Assert.Throws<NotSupportedException>(() => ct.isinf(integers));
        Assert.Throws<NotSupportedException>(() => ct.isnan(integers));
        Assert.Throws<NotSupportedException>(() => ct.powi(integers, integers));
    }

    [Fact]
    public void FloorAndCeilingDivisionTakeIntegersOnly()
    {
        AssertRefusesIntegerDivision(7.0);
        AssertRefusesIntegerDivision(7.0f);
        AssertRefusesIntegerDivision((Half)7.0f);
        AssertRefusesIntegerDivision(BFloat16.FromSingle(7.0f));

        // The remainder takes both.
        Assert.Equal(1.5f, ct.remainder(ct.full<float, shape<_1>>(7.5f), ct.full<float, shape<_1>>(2.0f))[0]);
    }

    [Theory]
    [InlineData(rounding_mode.round_ties_to_even, 1.0f)]
    [InlineData(rounding_mode.round_toward_zero, 1.0f)]
    [InlineData(rounding_mode.round_toward_negative, 1.0f)]
    [InlineData(rounding_mode.round_toward_positive, 1.0000001f)]
    public void ScansRoundWithEachArithmeticMode(rounding_mode mode, float expected)
    {
        const subnormals_rounding_mode keep = subnormals_rounding_mode.preserve_subnormals;
        var terms = new tile<float, shape<_2>>([1.0f, MathF.ScaleB(1.0f, -30)]);
        Assert.Equal([1.0f, expected], ToArray(ct.partial_sum(terms, 0, mode, keep)));

        // (1 + 2^-23) * (1 - 2^-24) lies just below the middle between 1 and 1 + 2^-23.
        var factors = new tile<float, shape<_2>>([MathF.BitIncrement(1.0f), MathF.BitDecrement(1.0f)]);
        Assert.Equal([MathF.BitIncrement(1.0f), expected], ToArray(ct.partial_prod(factors, 0, mode, keep)));
    }

    [Fact]
    public void ScansRefuseModesThatTheReferenceExcludes()
    {
        const rounding_mode even = rounding_mode.round_ties_to_even;
        const subnormals_rounding_mode keep = subnormals_rounding_mode.preserve_subnormals;
        const subnormals_rounding_mode flush = subnormals_rounding_mode.round_subnormals_to_zero;
        foreach (var mode in new[] { rounding_mode.round_ties_to_away, rounding_mode.round_approximate, rounding_mode.round_full })
        {
            AssertScansThrow<float, ArgumentException>(mode, keep);
        }

        AssertScansThrow<double, ArgumentException>(even, flush);
        AssertScansThrow<Half, ArgumentException>(even, flush);
        AssertScansThrow<BFloat16, ArgumentException>(even, flush);
        AssertScansThrow<int, NotSupportedException>(even, keep);
    }

    [Fact]
    public void IotaTakesIntegersThatHoldTheLastIndex()
    {
        Assert.Equal(127, ct.iota<sbyte, shape<_128>>()[127]);
        Assert.Equal(255, ct.iota<byte, shape<_256>>()[255]);
        Assert.Throws<OverflowException>(() => ct.iota<sbyte, shape<_256>>());
        Assert.Throws<OverflowException>(() => ct.iota<byte, shape<_512>>());
        Assert.Throws<NotSupportedException>(() => ct.iota<float, shape<_4>>());
        Assert.Throws<NotSupportedException>(() => ct.iota<Fp8E4M3, shape<_4>>());
    }

    [Fact]
    public void ScansArgExtremaAndBitwiseReductions()
    {
        var a = new tile<int, shape<_2, _4>>([1, 2, 3, 4, 2, 0, 2, 1]);
        Assert.Equal([1, 3, 6, 10, 2, 2, 4, 5], ToArray(ct.partial_sum(a, 1)));
        Assert.Equal([1, 2, 6, 24, 2, 0, 0, 0], ToArray(ct.partial_prod(a, 1)));
        Assert.Equal([3, 0], ToArray(ct.max_element<int, shape<_2, _4>, shape<_2, _1>>(a, 1)));
        Assert.Equal([0, 1], ToArray(ct.min_element<int, shape<_2, _4>, shape<_2, _1>>(a, 1)));

        var subTile = new tile<float, shape<_2>>([float.Epsilon, 1.0f]);
        var flushed = ct.partial_sum(subTile, 0, rounding_mode.round_ties_to_even, subnormals_rounding_mode.round_subnormals_to_zero);
        Assert.Equal(0.0f, flushed[0]);
        Assert.Equal(1.0f, flushed[1]);

        var bits = new tile<uint, shape<_4>>([0b1100U, 0b1010U, 0b1110U, 0b1001U]);
        Assert.Equal(0b1000U, ct.reduce_bitand<uint, shape<_4>, shape<_1>>(bits, 0)[0]);
        Assert.Equal(0b1111U, ct.reduce_bitor<uint, shape<_4>, shape<_1>>(bits, 0)[0]);
        Assert.Equal(0b0001U, ct.reduce_bitxor<uint, shape<_4>, shape<_1>>(bits, 0)[0]);
    }

    [Fact]
    public void CatInsertRepackCastBitcastAndAssumptions()
    {
        var left = new tile<int, shape<_2>>([1, 2]);
        var right = new tile<int, shape<_2>>([3, 4]);
        var joined = ct.cat<int, shape<_2>, shape<_2>, shape<_4>>(left, right, 0);
        Assert.Equal([1, 2, 3, 4], ToArray(joined));

        var inserted = ct.insert(joined, new tile<int, shape<_2>>([9, 8]), 1);
        Assert.Equal([1, 2, 3, 4], ToArray(joined));
        Assert.Equal([1, 2, 9, 8], ToArray(inserted));

        var quadrant = ct.insert(ct.iota<int, shape<_4, _4>>(), ct.iota<int, shape<_2, _2>>(), 0, 1);
        Assert.Equal([0, 1, 0, 1, 4, 5, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15], ToArray(quadrant));
        Assert.Throws<ArgumentOutOfRangeException>(() => ct.insert(joined, new tile<int, shape<_2>>([9, 8]), 2));

        var packedBytes = new tile<byte, shape<_1, _2>>([0x21, 0x43]);
        var unpacked = ct.repack<Fp4E2M1, byte, shape<_1, _2>, shape<_2, _2>>(packedBytes, 0);
        byte[] unpackedBits = [unpacked[0]._bits, unpacked[1]._bits, unpacked[2]._bits, unpacked[3]._bits];
        Assert.Equal([0x1, 0x3, 0x2, 0x4], unpackedBits);

        var bytes = new tile<byte, shape<_1, _2>>([0b00110011, 0b10101111]);
        var flags = ct.repack<bool, byte, shape<_1, _2>, shape<_1, _16>>(bytes, 1);
        Assert.Equal(
            [true, true, false, false, true, true, false, false, true, true, true, true, false, true, false, true],
            ToArray(flags));
        Assert.Equal([(byte)0b00110011, (byte)0b10101111], ToArray(ct.repack<byte, bool, shape<_1, _16>, shape<_1, _2>>(flags, 1)));

        var floats = new tile<float, shape<_2>>([1.5f, 1000.0f]);
        Assert.Equal([1, 1000], ToArray(ct.element_cast<int, float, shape<_2>>(floats)));
        Assert.Equal(0x7E, ct.element_cast<Fp8E4M3, float, shape<_2>>(floats)[1]._bits);

        var bitcasted = ct.element_bitcast<uint, float, shape<_1>>(new tile<float, shape<_1>>([1.0f]));
        Assert.Equal(0x3F800000U, bitcasted[0]);
        Assert.Throws<ArgumentException>(() => ct.element_bitcast<ulong, float, shape<_1>>(new tile<float, shape<_1>>([1.0f])));

        Assert.Equal(7, ct.assume_aligned_strided(7, 16, 4));
        Assert.Equal([1, 2], ToArray(ct.assume_aligned(left, 16)));
        Assert.Equal([1, 2], ToArray(ct.assume_blocked(left, 2)));
        Assert.Equal(5, ct.assume_bounded(5, 0, 10));
        Assert.Equal(5, ct.assume_bounded_above(5, 10));
        Assert.Equal(5, ct.assume_bounded_below(5, 0));
        Assert.Equal(8, ct.assume_divisible(8, 4));
        Assert.Equal(8, ct.assume_divisible_strided(8, 4, 2));
    }

    [Fact]
    public void CutileHintAttributeAndEnumsMatchSpec()
    {
        var attr = typeof(TileTests)
            .GetMethod(nameof(HintedKernel), BindingFlags.NonPublic | BindingFlags.Static)!
            .GetCustomAttribute<CutileHintAttribute>()!;
        Assert.Equal(90, attr.Arch);
        Assert.Equal(4, attr.NumCtaInCga);
        Assert.Equal(2, attr.Occupancy);
        Assert.Equal(8, attr.NumWorkerWarpsPerCta);
        Assert.Equal(3, attr.Latency);
        Assert.False(attr.AllowTma);

        var defaults = new CutileHintAttribute(0);
        Assert.True(defaults.AllowTma);
        Assert.Throws<ArgumentOutOfRangeException>(() => defaults.NumCtaInCga = 3);
        Assert.Throws<ArgumentOutOfRangeException>(() => defaults.Occupancy = 33);
        Assert.Throws<ArgumentOutOfRangeException>(() => defaults.NumWorkerWarpsPerCta = 6);
        Assert.Throws<ArgumentOutOfRangeException>(() => defaults.Latency = 11);

        Assert.Equal(0, (int)rounding_mode.round_ties_to_even);
        Assert.Equal(1, (int)rounding_mode.round_toward_zero);
        Assert.Equal(2, (int)rounding_mode.round_toward_negative);
        Assert.Equal(3, (int)rounding_mode.round_toward_positive);
        Assert.Equal(4, (int)rounding_mode.round_approximate);
        Assert.Equal(5, (int)rounding_mode.round_full);
        Assert.Equal(6, (int)rounding_mode.round_ties_to_away);
        Assert.Equal(0, (int)saturation_mode.saturate_none);
        Assert.Equal(1, (int)saturation_mode.saturate_finite);
        Assert.Equal(0, (int)thread_scope.system);
        Assert.Equal(1, (int)thread_scope.device);
        Assert.Equal(2, (int)thread_scope.block);
        Assert.Equal(0, (int)subnormals_rounding_mode.preserve_subnormals);
        Assert.Equal(1, (int)subnormals_rounding_mode.round_subnormals_to_zero);
        Assert.Equal(0, (int)nan_propagation_mode.suppress_nan);
        Assert.Equal(1, (int)nan_propagation_mode.propagate_nan);
        Assert.Equal(0, (int)memory_order.relaxed);
        Assert.Equal(1, (int)memory_order.acquire);
        Assert.Equal(2, (int)memory_order.release);
        Assert.Equal(3, (int)memory_order.acq_rel);
    }

    [Fact]
    public void ElementCastFollowsScalarConversion()
    {
        int[] truncated = [Cast<int, float>(1.5f), Cast<int, float>(2.7f), Cast<int, float>(-1.5f)];
        Assert.Equal([1, 2, -1], truncated);
        Assert.Equal(0x7E, Cast<Fp8E4M3, float>(1000f)._bits);
        Assert.Equal(0x7B, Cast<Fp8E5M2, float>(1e6f)._bits);
        Assert.Equal(0x81, Cast<Fp8E8M0, float>(2.5f)._bits);
        Assert.Equal(0x07, Cast<Fp4E2M1, float>(float.NaN)._bits);
        Assert.Equal(Half.PositiveInfinity, Cast<Half, float>(1e6f));

        Assert.Equal(1, Cast<int, bool>(true));
        Assert.Equal(1.0f, Cast<float, bool>(true));
        Assert.Equal(0x38, Cast<Fp8E4M3, bool>(true)._bits);
        Assert.True(Cast<bool, int>(5));
        Assert.Equal((byte)44, Cast<byte, int>(300));
        Assert.Equal(uint.MaxValue, Cast<uint, int>(-1));
        Assert.Equal(16777216f, Cast<float, int>(16777217));
        Assert.Equal(0x7E, Cast<Fp8E4M3, int>(1000)._bits);
        Assert.Equal(0xB5, Cast<Fp8E8M0, long>((1L << 53) + 1)._bits);
        Assert.True(Cast<bool, float>(0.5f));
        Assert.False(Cast<bool, float>(-0.0f));
        Assert.True(Cast<bool, float>(float.NaN));
        Assert.True(Cast<bool, Fp8E4M3>(Cast<Fp8E4M3, float>(1000f)));
        Assert.Equal(448, Cast<int, Fp8E4M3>(Cast<Fp8E4M3, float>(1000f)));
        Assert.Equal(448f, Cast<float, Fp8E4M3>(Cast<Fp8E4M3, float>(1000f)));
        Assert.Equal(0x7E, Cast<Fp8E4M3, Fp8E5M2>(Cast<Fp8E5M2, float>(1e6f))._bits);
    }

    [Fact]
    public void ElementCastOffersOnlyTheListedModes()
    {
        var wide = new tile<double, shape<_1>>([1.0 + (5.0 / 67108864.0)]);
        Assert.Equal(0x3F800001U, BitConverter.SingleToUInt32Bits(ct.element_cast<float, double, shape<_1>>(wide, rounding_mode.round_ties_to_even)[0]));
        Assert.Equal(0x3F800000U, BitConverter.SingleToUInt32Bits(ct.element_cast<float, double, shape<_1>>(wide, rounding_mode.round_toward_zero)[0]));

        var large = new tile<float, shape<_2>>([100000.0f, float.NaN]);
        Assert.Equal([(short)32767, (short)0], ToArray(ct.element_cast<short, float, shape<_2>>(large, saturation_mode.saturate_finite)));

        Assert.Throws<ArgumentException>(() => ct.element_cast<int, float, shape<_2>>(large, rounding_mode.round_toward_zero));
        Assert.Throws<ArgumentException>(() => ct.element_cast<float, double, shape<_1>>(wide, rounding_mode.round_ties_to_away));
        Assert.Throws<ArgumentException>(() => ct.element_cast<Fp8E4M3, float, shape<_2>>(large, rounding_mode.round_toward_zero));
        Assert.Throws<ArgumentException>(() => ct.element_cast<Half, float, shape<_2>>(large, rounding_mode.round_toward_negative));
        Assert.Throws<ArgumentException>(() => ct.element_cast<Half, float, shape<_2>>(large, saturation_mode.saturate_finite));
    }

    [Theory]
    [InlineData(rounding_mode.round_ties_to_even, 0x3FC00002U)]
    [InlineData(rounding_mode.round_toward_zero, 0x3FC00001U)]
    public void PartialProdRoundsWithTheRequestedMode(rounding_mode rounding, uint expected)
    {
        // (1 + 2^-23) * 1.5 lies halfway between 0x3FC00001 and 0x3FC00002.
        var x = new tile<float, shape<_2>>([BitConverter.UInt32BitsToSingle(0x3F800001U), 1.5f]);
        var result = ct.partial_prod(x, 0, rounding, subnormals_rounding_mode.preserve_subnormals);
        Assert.Equal([0x3F800001U, expected], Bits(result));
    }

    [Fact]
    public void PartialProdFlushesSubnormalInputsAndResultsKeepingTheSign()
    {
        const subnormals_rounding_mode flush = subnormals_rounding_mode.round_subnormals_to_zero;
        const rounding_mode even = rounding_mode.round_ties_to_even;

        // 2^-149 is a subnormal input: flushed to zero before it is multiplied by 2^100.
        var input = new tile<float, shape<_2>>([float.Epsilon, MathF.ScaleB(1.0f, 100)]);
        Assert.Equal([0U, 0U], Bits(ct.partial_prod(input, 0, even, flush)));
        Assert.Equal([1U, 0x27000000U], Bits(ct.partial_prod(input, 0)));

        // -2^-100 * 2^-40 = -2^-140 is a subnormal result.
        var result = new tile<float, shape<_2>>([-MathF.ScaleB(1.0f, -100), MathF.ScaleB(1.0f, -40)]);
        Assert.Equal([0x8D800000U, 0x80000000U], Bits(ct.partial_prod(result, 0, even, flush)));
        Assert.Equal([0x8D800000U, 0x80000200U], Bits(ct.partial_prod(result, 0)));
    }

    [Theory]
    [InlineData(rounding_mode.round_ties_to_even, 0x3F800000U)]
    [InlineData(rounding_mode.round_toward_positive, 0x3F800001U)]
    public void PartialSumRoundsWithTheRequestedMode(rounding_mode rounding, uint expected)
    {
        var x = new tile<float, shape<_2>>([1.0f, MathF.ScaleB(1.0f, -30)]);
        var result = ct.partial_sum(x, 0, rounding, subnormals_rounding_mode.preserve_subnormals);
        Assert.Equal([0x3F800000U, expected], Bits(result));
    }

    [Fact]
    public void PartialSumKeepsAFirstNegativeZero()
    {
        var x = new tile<float, shape<_2>>([-0.0f, -0.0f]);
        Assert.Equal([0x80000000U, 0x80000000U], Bits(ct.partial_sum(x, 0)));
    }

    [Theory]
    [InlineData(float.NaN, 1.0f, 3.0f, 2.0f, 2, 1)]
    [InlineData(3.0f, float.NaN, 1.0f, float.NaN, 0, 2)]
    [InlineData(float.NaN, float.NaN, float.NaN, float.NaN, 0, 0)]
    public void ArgExtremaNeverChooseNaNOverANumber(float a, float b, float c, float d, int max, int min)
    {
        var x = new tile<float, shape<_4>>([a, b, c, d]);
        Assert.Equal(max, ct.max_element<float, shape<_4>, shape<_1>>(x, 0)[0]);
        Assert.Equal(min, ct.min_element<float, shape<_4>, shape<_1>>(x, 0)[0]);
    }

    private static void AssertRefusesArithmetic<T>(T one)
        where T : struct
    {
        var x = ct.full<T, shape<_1>>(one);
        var y = ct.full<T, shape<_1>>(one);
        Action[] calls =
        [
            () => ct.add(x, y),
            () => ct.sub(x, y),
            () => ct.mul(x, y),
            () => ct.div(x, y),
            () => ct.remainder(x, y),
            () => ct.min(x, y),
            () => ct.max(x, y),
            () => ct.exp(x),
            () => ct.pow(x, y),
            () => ct.powi(x, ct.ones<int, shape<_1>>()),
            () => ct.sum<T, shape<_1>, shape<_1>>(x, 0),
            () => ct.partial_sum(x, 0),
            () => ct.partial_prod(x, 0),
            () => ct.max_element<T, shape<_1>, shape<_1>>(x, 0),
            () => ct.min_element<T, shape<_1>, shape<_1>>(x, 0),
            () => _ = -x,
            () => _ = x == y,
            () => _ = x != y,
            () => _ = x < y,
            () => _ = x <= y,
            () => _ = x > y,
            () => _ = x >= y,
        ];
        foreach (var call in calls)
        {
            Assert.Throws<NotSupportedException>(call);
        }

        // What the reference allows for these types still works.
        Assert.False(ct.isnan(x)[0]);
        Assert.False(ct.isinf(x)[0]);
        Assert.Equal(one, ct.select(ct.full<bool, shape<_1>>(true), x, x)[0]);
        Assert.Equal(one, ct.ones<T, shape<_1>>()[0]);
        Assert.Equal(1.0f, ct.element_cast<float, T, shape<_1>>(x)[0]);
    }

    private static void AssertRefusesIntegerDivision<T>(T seven)
        where T : struct
    {
        var x = ct.full<T, shape<_1>>(seven);
        Assert.Throws<NotSupportedException>(() => ct.floordiv(x, x));
        Assert.Throws<NotSupportedException>(() => ct.ceildiv(x, x));
    }

    private static void AssertScansThrow<T, TException>(rounding_mode rounding, subnormals_rounding_mode subnormals)
        where T : struct
        where TException : Exception
    {
        var x = ct.ones<T, shape<_2>>();
        Assert.Throws<TException>(() => ct.partial_sum(x, 0, rounding, subnormals));
        Assert.Throws<TException>(() => ct.partial_prod(x, 0, rounding, subnormals));
    }

    private static TDst Cast<TDst, TSrc>(TSrc value)
        where TDst : struct
        where TSrc : struct =>
        ct.element_cast<TDst, TSrc, shape<_1>>(new tile<TSrc, shape<_1>>([value]))[0];

    private static uint[] Bits<S>(tile<float, S> t)
        where S : struct, IShape => Array.ConvertAll(ToArray(t), BitConverter.SingleToUInt32Bits);

    private static T[] ToArray<T, S>(tile<T, S> t)
        where T : struct
        where S : struct, IShape
    {
        var arr = new T[t.Length];
        for (var i = 0; i < arr.Length; i++)
        {
            arr[i] = t[i];
        }

        return arr;
    }
}
