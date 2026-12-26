using System.Numerics;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>Conversions against the exact value of the input, rounded or clamped from the definition.</summary>
public sealed class ConversionTests
{
    // In the order the calls are listed in each test.
    private static readonly ExactRounding.Mode[] Modes =
    [
        ExactRounding.Mode.NearestEven, ExactRounding.Mode.TowardZero, ExactRounding.Mode.Up, ExactRounding.Mode.Down,
    ];

    [Fact]
    public void BitsAreReadUnchanged()
    {
        Assert.Equal(0x3F800000, CudaCalls.__float_as_int(1f));
        Assert.Equal(0xBF800000U, CudaCalls.__float_as_uint(-1f));
        Assert.Equal(-2f, CudaCalls.__int_as_float(unchecked((int)0xC0000000)));
        Assert.Equal(2f, CudaCalls.__uint_as_float(0x40000000));
        Assert.Equal(0x3FF0000000000000, CudaCalls.__double_as_longlong(1.0));
        Assert.Equal(-2.0, CudaCalls.__longlong_as_double(unchecked((long)0xC000000000000000)));
        Assert.Equal(0x400921FB, CudaCalls.__double2hiint(Math.PI));
        Assert.Equal(0x54442D18, CudaCalls.__double2loint(Math.PI));
        Assert.Equal(Math.PI, CudaCalls.__hiloint2double(0x400921FB, 0x54442D18));
        foreach (var bits in Inputs.Values32)
        {
            // Every pattern, NaN payloads included.
            Assert.Equal(bits, CudaCalls.__float_as_uint(CudaCalls.__uint_as_float(bits)));
            Assert.Equal((int)bits, CudaCalls.__float_as_int(CudaCalls.__int_as_float((int)bits)));
        }

        foreach (var bits in Inputs.Values64)
        {
            var x = CudaCalls.__longlong_as_double((long)bits);
            Assert.Equal((long)bits, CudaCalls.__double_as_longlong(x));
            Assert.Equal((int)(bits >> 32), CudaCalls.__double2hiint(x));
            Assert.Equal((int)bits, CudaCalls.__double2loint(x));
            Assert.Equal((long)bits, CudaCalls.__double_as_longlong(CudaCalls.__hiloint2double((int)(bits >> 32), (int)bits)));
        }
    }

    [Fact]
    public void IntegersRoundToFloatAndDouble()
    {
        foreach (var x in WideIntegers())
        {
            var i = (int)x;
            var u = (uint)x;
            var l = (long)x;
            Singles(i, [CudaCalls.__int2float_rn(i), CudaCalls.__int2float_rz(i), CudaCalls.__int2float_ru(i), CudaCalls.__int2float_rd(i)]);
            Singles(u, [CudaCalls.__uint2float_rn(u), CudaCalls.__uint2float_rz(u), CudaCalls.__uint2float_ru(u), CudaCalls.__uint2float_rd(u)]);
            Singles(l, [CudaCalls.__ll2float_rn(l), CudaCalls.__ll2float_rz(l), CudaCalls.__ll2float_ru(l), CudaCalls.__ll2float_rd(l)]);
            Singles(x, [CudaCalls.__ull2float_rn(x), CudaCalls.__ull2float_rz(x), CudaCalls.__ull2float_ru(x), CudaCalls.__ull2float_rd(x)]);
            Doubles(l, [CudaCalls.__ll2double_rn(l), CudaCalls.__ll2double_rz(l), CudaCalls.__ll2double_ru(l), CudaCalls.__ll2double_rd(l)]);
            Doubles(x, [CudaCalls.__ull2double_rn(x), CudaCalls.__ull2double_rz(x), CudaCalls.__ull2double_ru(x), CudaCalls.__ull2double_rd(x)]);
            Assert.Equal(i, (BigInteger)CudaCalls.__int2double_rn(i));
            Assert.Equal(u, (BigInteger)CudaCalls.__uint2double_rn(u));
        }
    }

    [Fact]
    public void DoublesRoundToFloat()
    {
        var inputs = Inputs.Random(12, 1000).Concat(Inputs.Values64).Select(BitConverter.UInt64BitsToDouble).ToList();

        // Each float, the point halfway to the next one and the doubles beside both.
        uint[] floats =
        [
            0, 1, 2, 0x007FFFFF, 0x00800000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x7F7FFFFE, 0x7F7FFFFF,
            .. Inputs.Random(13, 150).Select(x => (uint)x % 0x7F800000),
        ];
        foreach (var bits in floats)
        {
            double low = BitConverter.UInt32BitsToSingle(bits);
            var high = bits == 0x7F7FFFFF ? Math.ScaleB(1, 128) : BitConverter.UInt32BitsToSingle(bits + 1);
            foreach (var x in (double[])[low, (low + high) / 2, high])
            {
                inputs.AddRange([x, -x, Math.BitIncrement(x), Math.BitDecrement(x), -Math.BitIncrement(x), -Math.BitDecrement(x)]);
            }
        }

        foreach (ref var x in CollectionsMarshal.AsSpan(inputs))
        {
            float[] actual =
            [
                CudaFloat.__double2float_rn(x), CudaFloat.__double2float_rz(x), CudaFloat.__double2float_ru(x), CudaFloat.__double2float_rd(x),
            ];
            for (var m = 0; m < Modes.Length; m++)
            {
                if (double.IsNaN(x))
                {
                    Assert.True(float.IsNaN(actual[m]));
                    continue;
                }

                var expected = double.IsInfinity(x)
                    ? (float)x
                    : ReferenceRounding.ToSingle(BigInteger.Abs(ReferenceRounding.Exact(x)), double.IsNegative(x), Modes[m]);
                Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual[m]));
            }
        }
    }

    [Fact]
    public void FloatsAndDoublesRoundToIntegersAndClamp()
    {
        var doubles = Inputs.Random(14, 750).Concat(Inputs.Values64).Select(BitConverter.UInt64BitsToDouble)
            .Concat(Inputs.Random(15, 750).Select(x => (double)(long)x / (1L << (int)(x % 63))))
            .Concat(AroundIntegerEnds())
            .ToArray();
        foreach (var x in doubles)
        {
            Check(x, int.MinValue, int.MaxValue, int.MinValue, [CudaCalls.__double2int_rn(x), CudaCalls.__double2int_rz(x), CudaCalls.__double2int_ru(x), CudaCalls.__double2int_rd(x)]);
            Check(x, 0, uint.MaxValue, 0x80000000U, [CudaCalls.__double2uint_rn(x), CudaCalls.__double2uint_rz(x), CudaCalls.__double2uint_ru(x), CudaCalls.__double2uint_rd(x)]);
            Check(x, long.MinValue, long.MaxValue, long.MinValue, [CudaCalls.__double2ll_rn(x), CudaCalls.__double2ll_rz(x), CudaCalls.__double2ll_ru(x), CudaCalls.__double2ll_rd(x)]);
            Check(x, 0, ulong.MaxValue, 1UL << 63, [CudaCalls.__double2ull_rn(x), CudaCalls.__double2ull_rz(x), CudaCalls.__double2ull_ru(x), CudaCalls.__double2ull_rd(x)]);
        }

        var singles = Inputs.Values32.Concat(Inputs.Random(16, 750).Select(x => (uint)x))
            .Select(BitConverter.UInt32BitsToSingle)
            .Concat(doubles.Select(x => (float)x))
            .Concat(AroundIntegerEnds().SelectMany(x => (float[])[MathF.BitDecrement((float)x), MathF.BitIncrement((float)x)]));
        foreach (var x in singles)
        {
            // A NaN float gives 0 for the 32-bit results and the highest bit for the 64-bit ones.
            Check(x, int.MinValue, int.MaxValue, 0, [CudaFloat.__float2int_rn(x), CudaFloat.__float2int_rz(x), CudaFloat.__float2int_ru(x), CudaFloat.__float2int_rd(x)]);
            Check(x, 0, uint.MaxValue, 0, [CudaFloat.__float2uint_rn(x), CudaFloat.__float2uint_rz(x), CudaFloat.__float2uint_ru(x), CudaFloat.__float2uint_rd(x)]);
            Check(x, long.MinValue, long.MaxValue, long.MinValue, [CudaFloat.__float2ll_rn(x), CudaFloat.__float2ll_rz(x), CudaFloat.__float2ll_ru(x), CudaFloat.__float2ll_rd(x)]);
            Check(x, 0, ulong.MaxValue, 1UL << 63, [CudaFloat.__float2ull_rn(x), CudaFloat.__float2ull_rz(x), CudaFloat.__float2ull_ru(x), CudaFloat.__float2ull_rd(x)]);
        }
    }

    private static IEnumerable<double> AroundIntegerEnds()
    {
        double[] points =
        [
            0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3.5, 8388607.5, 2147483646.5, 2147483647, 2147483647.5, 2147483648,
            2147483648.5, 2147483649, 4294967294.5, 4294967295, 4294967295.5, 4294967296, Math.ScaleB(1, 52),
            Math.ScaleB(1, 63), Math.ScaleB(1, 64), double.MaxValue, double.PositiveInfinity, double.NaN, double.Epsilon,
        ];
        return points.SelectMany(p => (double[])[p, -p, Math.BitIncrement(p), Math.BitDecrement(p), -Math.BitIncrement(p), -Math.BitDecrement(p)]);
    }

    // Every list of a 64-bit integer that lies on, beside or halfway between floats and doubles, and random ones.
    private static IEnumerable<ulong> WideIntegers()
    {
        foreach (var x in Inputs.Values64.Concat(Inputs.Random(17, 500).Select((x, i) => x >> (i % 64))))
        {
            yield return x;
        }

        for (var top = 0; top < 64; top++)
        {
            foreach (var precision in (int[])[24, 53])
            {
                var half = top >= precision ? 1UL << (top - precision) : 0;
                foreach (var point in (ulong[])[1UL << top, (1UL << top) + half, (1UL << top) + (3 * half), (2UL << top) - half])
                {
                    foreach (var x in (ulong[])[point - 1, point, point + 1])
                    {
                        yield return x;
                        yield return 0 - x;
                    }
                }
            }
        }
    }

    private static void Singles(BigInteger x, float[] actual)
    {
        for (var m = 0; m < Modes.Length; m++)
        {
            var expected = ReferenceRounding.ToSingle(BigInteger.Abs(x) << ReferenceRounding.Scale, x.Sign < 0, Modes[m]);
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual[m]));
        }
    }

    private static void Doubles(BigInteger x, double[] actual)
    {
        for (var m = 0; m < Modes.Length; m++)
        {
            var expected = ReferenceRounding.ToDouble(BigInteger.Abs(x) << ReferenceRounding.Scale, x.Sign < 0, Modes[m]);
            Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual[m]));
        }
    }

    private static void Check<T>(double x, BigInteger smallest, BigInteger largest, BigInteger forNaN, T[] actual)
        where T : IBinaryInteger<T>
    {
        for (var m = 0; m < Modes.Length; m++)
        {
            var expected = double.IsNaN(x) ? forNaN
                : double.IsInfinity(x) ? (x > 0 ? largest : smallest)
                : BigInteger.Clamp(Whole(ReferenceRounding.Exact(x), Modes[m]), smallest, largest);
            Assert.Equal(expected, BigInteger.CreateChecked(actual[m]));
        }
    }

    private static BigInteger Whole(BigInteger scaled, ExactRounding.Mode mode)
    {
        // An arithmetic shift gives the whole number below.
        var floor = scaled >> ReferenceRounding.Scale;
        var rest = scaled - (floor << ReferenceRounding.Scale);
        var half = BigInteger.One << (ReferenceRounding.Scale - 1);
        var up = mode switch
        {
            ExactRounding.Mode.NearestEven => rest > half || (rest == half && !floor.IsEven),
            ExactRounding.Mode.TowardZero => !rest.IsZero && scaled.Sign < 0,
            ExactRounding.Mode.Up => !rest.IsZero,
            _ => false,
        };
        return up ? floor + 1 : floor;
    }
}
