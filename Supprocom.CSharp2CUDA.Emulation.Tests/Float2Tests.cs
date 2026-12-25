using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>A float2 call is the float call on each component.</summary>
public sealed class Float2Tests
{
    private static readonly (Func<float2, float2, float2> Pair, Func<float, float, float> One)[] Binary =
    [
        (CudaFloat.__fadd2_rn, CudaFloat.__fadd_rn),
        (CudaFloat.__fadd2_rz, CudaFloat.__fadd_rz),
        (CudaFloat.__fadd2_ru, CudaFloat.__fadd_ru),
        (CudaFloat.__fadd2_rd, CudaFloat.__fadd_rd),
        (CudaFloat.__fmul2_rn, CudaFloat.__fmul_rn),
        (CudaFloat.__fmul2_rz, CudaFloat.__fmul_rz),
        (CudaFloat.__fmul2_ru, CudaFloat.__fmul_ru),
        (CudaFloat.__fmul2_rd, CudaFloat.__fmul_rd),
        (CudaFloatFtz.__fadd2_rn, CudaFloatFtz.__fadd_rn),
        (CudaFloatFtz.__fadd2_rz, CudaFloatFtz.__fadd_rz),
        (CudaFloatFtz.__fadd2_ru, CudaFloatFtz.__fadd_ru),
        (CudaFloatFtz.__fadd2_rd, CudaFloatFtz.__fadd_rd),
        (CudaFloatFtz.__fmul2_rn, CudaFloatFtz.__fmul_rn),
        (CudaFloatFtz.__fmul2_rz, CudaFloatFtz.__fmul_rz),
        (CudaFloatFtz.__fmul2_ru, CudaFloatFtz.__fmul_ru),
        (CudaFloatFtz.__fmul2_rd, CudaFloatFtz.__fmul_rd),
    ];

    private static readonly (Func<float2, float2, float2, float2> Pair, Func<float, float, float, float> One)[] Ternary =
    [
        (CudaFloat.__ffma2_rn, CudaFloat.__fmaf_rn),
        (CudaFloat.__ffma2_rz, CudaFloat.__fmaf_rz),
        (CudaFloat.__ffma2_ru, CudaFloat.__fmaf_ru),
        (CudaFloat.__ffma2_rd, CudaFloat.__fmaf_rd),
        (CudaFloatFtz.__ffma2_rn, CudaFloatFtz.__fmaf_rn),
        (CudaFloatFtz.__ffma2_rz, CudaFloatFtz.__fmaf_rz),
        (CudaFloatFtz.__ffma2_ru, CudaFloatFtz.__fmaf_ru),
        (CudaFloatFtz.__ffma2_rd, CudaFloatFtz.__fmaf_rd),
    ];

    private static float[] Values { get; } = [.. SingleEdges, .. RandomSingles(72, 100)];

    [Fact]
    public void TwoOperands()
    {
        foreach (var (pair, one) in Binary)
        {
            for (var i = 0; i < Values.Length; i++)
            {
                for (var j = 0; j < Values.Length; j++)
                {
                    // Different numbers in the two components, so that a mix-up of them shows.
                    var (x, y) = (Values[i], Values[j]);
                    var (u, v) = (Values[Values.Length - 1 - i], Values[(j + 7) % Values.Length]);
                    var result = pair(CudaCalls.make_float2(x, u), CudaCalls.make_float2(y, v));
                    Same(one(x, y), result.x);
                    Same(one(u, v), result.y);
                }
            }
        }
    }

    [Fact]
    public void ThreeOperands()
    {
        foreach (var (pair, one) in Ternary)
        {
            for (var i = 0; i < Values.Length; i++)
            {
                for (var j = 0; j < Values.Length; j++)
                {
                    var (x, y, z) = (Values[i], Values[j], Values[(i + j) % Values.Length]);
                    var (u, v, w) = (Values[Values.Length - 1 - i], Values[(j + 7) % Values.Length], Values[(i + 3) % Values.Length]);
                    var result = pair(CudaCalls.make_float2(x, u), CudaCalls.make_float2(y, v), CudaCalls.make_float2(z, w));
                    Same(one(x, y, z), result.x);
                    Same(one(u, v, w), result.y);
                }
            }
        }
    }
}
