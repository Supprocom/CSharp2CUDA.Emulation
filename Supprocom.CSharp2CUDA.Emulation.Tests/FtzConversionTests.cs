using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>The conversions from and to float with denormals, in both choices of -ftz.</summary>
public sealed class FtzConversionTests
{
    // In the order rn, rz, ru, rd.
    private static readonly Func<float, long>[][] Plain =
    [
        [x => CudaFloat.__float2int_rn(x), x => CudaFloat.__float2int_rz(x), x => CudaFloat.__float2int_ru(x), x => CudaFloat.__float2int_rd(x)],
        [x => CudaFloat.__float2uint_rn(x), x => CudaFloat.__float2uint_rz(x), x => CudaFloat.__float2uint_ru(x), x => CudaFloat.__float2uint_rd(x)],
        [CudaFloat.__float2ll_rn, CudaFloat.__float2ll_rz, CudaFloat.__float2ll_ru, CudaFloat.__float2ll_rd],
        [x => (long)CudaFloat.__float2ull_rn(x), x => (long)CudaFloat.__float2ull_rz(x), x => (long)CudaFloat.__float2ull_ru(x), x => (long)CudaFloat.__float2ull_rd(x)],
    ];

    private static readonly Func<float, long>[][] Flushing =
    [
        [x => CudaFloatFtz.__float2int_rn(x), x => CudaFloatFtz.__float2int_rz(x), x => CudaFloatFtz.__float2int_ru(x), x => CudaFloatFtz.__float2int_rd(x)],
        [x => CudaFloatFtz.__float2uint_rn(x), x => CudaFloatFtz.__float2uint_rz(x), x => CudaFloatFtz.__float2uint_ru(x), x => CudaFloatFtz.__float2uint_rd(x)],
        [CudaFloatFtz.__float2ll_rn, CudaFloatFtz.__float2ll_rz, CudaFloatFtz.__float2ll_ru, CudaFloatFtz.__float2ll_rd],
        [x => (long)CudaFloatFtz.__float2ull_rn(x), x => (long)CudaFloatFtz.__float2ull_rz(x), x => (long)CudaFloatFtz.__float2ull_ru(x), x => (long)CudaFloatFtz.__float2ull_rd(x)],
    ];

    [Theory]
    [InlineData(float.Epsilon)]
    [InlineData(1e-40f)]
    [InlineData(1.1754942E-38f)]
    public void DenormalToInteger(float denormal)
    {
        // int, uint, long, ulong. An unsigned result can't go below 0.
        for (var type = 0; type < Plain.Length; type++)
        {
            var below = type % 2 == 0 ? -1L : 0L;
            Assert.Equal([0L, 0L, 1L, 0L], Plain[type].Select(convert => convert(denormal)));
            Assert.Equal([0L, 0L, 0L, below], Plain[type].Select(convert => convert(-denormal)));
            Assert.Equal([0L, 0L, 0L, 0L], Flushing[type].Select(convert => convert(denormal)));
            Assert.Equal([0L, 0L, 0L, 0L], Flushing[type].Select(convert => convert(-denormal)));
        }
    }

    [Fact]
    public void OtherInputsConvertTheSameInBothChoices()
    {
        foreach (var x in SingleEdges.Concat(RandomSingles(71, 5000)).Where(x => !float.IsSubnormal(x)))
        {
            for (var type = 0; type < Plain.Length; type++)
            {
                Assert.Equal(Plain[type].Select(convert => convert(x)), Flushing[type].Select(convert => convert(x)));
            }
        }
    }

    // A double, what it rounds to in the order rn, rz, ru, rd, and the same with -ftz=true.
    [Fact]
    public void DoubleThatRoundsToAFloatDenormal()
    {
        const float Smallest = float.Epsilon;
        const float Largest = 1.1754942E-38f;
        const float Normal = 1.1754944E-38f;
        var between = ((double)Largest + Normal) / 2;
        (double X, float[] Kept, float[] Flushed)[] rows =
        [
            // The float nearest to 1e-40 lies below it.
            (1e-40, [1e-40f, 1e-40f, MathF.BitIncrement(1e-40f), 1e-40f], [0, 0, 0, 0]),
            (-1e-40, [-1e-40f, -1e-40f, -1e-40f, -MathF.BitIncrement(1e-40f)], [-0f, -0f, -0f, -0f]),
            (1e-300, [0, 0, Smallest, 0], [0, 0, 0, 0]),
            (-1e-300, [-0f, -0f, -0f, -Smallest], [-0f, -0f, -0f, -0f]),

            // Just under the smallest normal float: where it rounds up to it, nothing is flushed.
            (between, [Normal, Largest, Normal, Largest], [Normal, 0, Normal, 0]),
            (-between, [-Normal, -Largest, -Largest, -Normal], [-Normal, -0f, -0f, -Normal]),
        ];
        foreach (var (x, kept, flushed) in rows)
        {
            float[] plain =
            [
                CudaFloat.__double2float_rn(x), CudaFloat.__double2float_rz(x),
                CudaFloat.__double2float_ru(x), CudaFloat.__double2float_rd(x),
            ];
            float[] flushing =
            [
                CudaFloatFtz.__double2float_rn(x), CudaFloatFtz.__double2float_rz(x),
                CudaFloatFtz.__double2float_ru(x), CudaFloatFtz.__double2float_rd(x),
            ];
            for (var mode = 0; mode < plain.Length; mode++)
            {
                Same(kept[mode], plain[mode]);
                Same(flushed[mode], flushing[mode]);
            }
        }
    }

    // C#'s conversion of a float to double keeps a denormal; -ftz=true in CUDA would not.
    [Fact]
    public void MixedMaximumAndMinimumDoNotFlush()
    {
        Same(1e-40f, CudaCalls.max(1e-40f, -2.0));
        Same(1e-40f, CudaCalls.min(1e-40f, 2.0));
    }
}
