using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>With -ftz=true a call is the same call on flushed operands with a flushed result.</summary>
public sealed class FtzRoundingTests
{
    private const float SmallestNormal = 1.1754944E-38f;

    private static readonly (Func<float, float, float> Flushing, Func<float, float, float> Plain)[] Binary =
    [
        (CudaFloatFtz.__fadd_rn, CudaFloat.__fadd_rn),
        (CudaFloatFtz.__fadd_rz, CudaFloat.__fadd_rz),
        (CudaFloatFtz.__fadd_ru, CudaFloat.__fadd_ru),
        (CudaFloatFtz.__fadd_rd, CudaFloat.__fadd_rd),
        (CudaFloatFtz.__fsub_rn, CudaFloat.__fsub_rn),
        (CudaFloatFtz.__fsub_rz, CudaFloat.__fsub_rz),
        (CudaFloatFtz.__fsub_ru, CudaFloat.__fsub_ru),
        (CudaFloatFtz.__fsub_rd, CudaFloat.__fsub_rd),
        (CudaFloatFtz.__fmul_rn, CudaFloat.__fmul_rn),
        (CudaFloatFtz.__fmul_rz, CudaFloat.__fmul_rz),
        (CudaFloatFtz.__fmul_ru, CudaFloat.__fmul_ru),
        (CudaFloatFtz.__fmul_rd, CudaFloat.__fmul_rd),
        (CudaFloatFtz.__fdiv_rn, CudaFloat.__fdiv_rn),
        (CudaFloatFtz.__fdiv_rz, CudaFloat.__fdiv_rz),
        (CudaFloatFtz.__fdiv_ru, CudaFloat.__fdiv_ru),
        (CudaFloatFtz.__fdiv_rd, CudaFloat.__fdiv_rd),
    ];

    private static readonly (Func<float, float> Flushing, Func<float, float> Plain)[] Unary =
    [
        (CudaFloatFtz.__frcp_rn, CudaFloat.__frcp_rn),
        (CudaFloatFtz.__frcp_rz, CudaFloat.__frcp_rz),
        (CudaFloatFtz.__frcp_ru, CudaFloat.__frcp_ru),
        (CudaFloatFtz.__frcp_rd, CudaFloat.__frcp_rd),
        (CudaFloatFtz.__fsqrt_rn, CudaFloat.__fsqrt_rn),
        (CudaFloatFtz.__fsqrt_rz, CudaFloat.__fsqrt_rz),
        (CudaFloatFtz.__fsqrt_ru, CudaFloat.__fsqrt_ru),
        (CudaFloatFtz.__fsqrt_rd, CudaFloat.__fsqrt_rd),
        (CudaFloatFtz.__frsqrt_rn, CudaFloat.__frsqrt_rn),
    ];

    private static readonly (Func<float, float, float, float> Flushing, Func<float, float, float, float> Plain,
        Func<float, float, float, float> Ieee)[] Ternary =
    [
        (CudaFloatFtz.__fmaf_rn, CudaFloat.__fmaf_rn, CudaCalls.__fmaf_ieee_rn),
        (CudaFloatFtz.__fmaf_rz, CudaFloat.__fmaf_rz, CudaCalls.__fmaf_ieee_rz),
        (CudaFloatFtz.__fmaf_ru, CudaFloat.__fmaf_ru, CudaCalls.__fmaf_ieee_ru),
        (CudaFloatFtz.__fmaf_rd, CudaFloat.__fmaf_rd, CudaCalls.__fmaf_ieee_rd),
    ];

    // Edges, any bits, and numbers around the smallest normal one, where the flushing decides.
    private static float[] Values { get; } =
    [
        .. SingleEdges,
        .. RandomSingles(61, 100),
        .. Inputs.Random(62, 100).Select(bits =>
            BitConverter.UInt32BitsToSingle((uint)(bits & 0x80FF_FFFF) + (uint)((bits >> 40) & 0x3F))),
    ];

    [Fact]
    public void TwoOperands()
    {
        foreach (var (flushing, plain) in Binary)
        {
            foreach (var x in Values)
            {
                foreach (var y in Values)
                {
                    Same(Flushed(plain(Flushed(x), Flushed(y))), flushing(x, y));
                }
            }
        }
    }

    [Fact]
    public void OneOperand()
    {
        var values = Values.Concat(RandomSingles(63, 4000)).ToArray();
        foreach (var (flushing, plain) in Unary)
        {
            foreach (var x in values)
            {
                Same(Flushed(plain(Flushed(x))), flushing(x));
            }
        }
    }

    [Fact]
    public void FusedMultiplyAddFlushesAndTheIeeeOneDoesNot()
    {
        float[] addends = [0, -0f, 1, 1e-40f, -1e-40f, SmallestNormal, -SmallestNormal];
        foreach (var (flushing, plain, ieee) in Ternary)
        {
            foreach (var x in Values)
            {
                foreach (var y in Values)
                {
                    foreach (var z in addends)
                    {
                        Same(Flushed(plain(Flushed(x), Flushed(y), Flushed(z))), flushing(x, y, z));
                        Same(plain(x, y, z), ieee(x, y, z));
                    }
                }
            }
        }

        Same(1e-40f, CudaCalls.__fmaf_ieee_rn(1e-40f, 1, 0));
        Same(0f, CudaFloatFtz.__fmaf_rn(1e-40f, 1, 0));
    }

    [Fact]
    public void DenormalsOfEitherSide()
    {
        Same(0f, CudaFloatFtz.__fadd_rn(1e-40f, 1e-40f));
        Same(-0f, CudaFloatFtz.__fmul_rn(SmallestNormal, -0.5f));
        Same(0f, CudaFloatFtz.__fsub_ru(MathF.BitIncrement(SmallestNormal), SmallestNormal));
        Same(SmallestNormal, CudaFloatFtz.__fsub_ru(SmallestNormal, MathF.BitDecrement(SmallestNormal)));
        Same(1f, CudaFloatFtz.__fadd_ru(1, 1e-40f));
        Same(MathF.BitIncrement(1), CudaFloat.__fadd_ru(1, 1e-40f));
    }

    private static float Flushed(float x) => MathF.Abs(x) < SmallestNormal ? MathF.CopySign(0, x) : x;
}
