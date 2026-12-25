using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>The "returns" lists of the intrinsics pages, in every rounding direction.</summary>
public sealed class RoundingSpecialValueTests
{
    private const double Inf = double.PositiveInfinity;
    private const double NaN = double.NaN;

    private static readonly Func<double, double, double>[] Add =
        [CudaCalls.__dadd_rn, CudaCalls.__dadd_rz, CudaCalls.__dadd_ru, CudaCalls.__dadd_rd];

    private static readonly Func<double, double, double>[] Subtract =
        [CudaCalls.__dsub_rn, CudaCalls.__dsub_rz, CudaCalls.__dsub_ru, CudaCalls.__dsub_rd];

    private static readonly Func<double, double, double>[] Multiply =
        [CudaCalls.__dmul_rn, CudaCalls.__dmul_rz, CudaCalls.__dmul_ru, CudaCalls.__dmul_rd];

    private static readonly Func<double, double, double>[] Divide =
        [CudaCalls.__ddiv_rn, CudaCalls.__ddiv_rz, CudaCalls.__ddiv_ru, CudaCalls.__ddiv_rd];

    private static readonly Func<double, double, double, double>[] Fused =
        [CudaCalls.__fma_rn, CudaCalls.__fma_rz, CudaCalls.__fma_ru, CudaCalls.__fma_rd];

    [Fact]
    public void Sums()
    {
        foreach (var add in Add)
        {
            Same(Inf, add(1, Inf));
            Same(-Inf, add(-Inf, -Inf));
            Same(NaN, add(Inf, -Inf));
            Same(0.0, add(0.0, 0.0));
            Same(-0.0, add(-0.0, -0.0));
            Same(NaN, add(NaN, 1));
        }

        foreach (var subtract in Subtract)
        {
            Same(Inf, subtract(Inf, 1));
            Same(-Inf, subtract(1, Inf));
            Same(NaN, subtract(Inf, Inf));
            Same(-Inf, subtract(-Inf, Inf));
            Same(0.0, subtract(0.0, -0.0));
            Same(-0.0, subtract(-0.0, 0.0));
            Same(NaN, subtract(1, NaN));
        }

        for (var mode = 0; mode < Add.Length; mode++)
        {
            // Only rounding down, the last one, turns an exact zero sum into -0.
            var zero = ReferenceEquals(Add[mode], Add[^1]) ? -0.0 : 0.0;
            Same(zero, Add[mode](2, -2));
            Same(zero, Add[mode](0.0, -0.0));
            Same(zero, Subtract[mode](2, 2));
            Same(zero, Subtract[mode](-0.0, -0.0));
        }
    }

    [Fact]
    public void ProductsAndQuotients()
    {
        foreach (var multiply in Multiply)
        {
            Same(-Inf, multiply(-2, Inf));
            Same(NaN, multiply(0.0, Inf));
            Same(-0.0, multiply(-0.0, 2));
            Same(NaN, multiply(NaN, 2));
        }

        foreach (var divide in Divide)
        {
            Same(NaN, divide(0.0, -0.0));
            Same(NaN, divide(Inf, -Inf));
            Same(-0.0, divide(2, -Inf));
            Same(-Inf, divide(Inf, -2));
            Same(-Inf, divide(2, -0.0));
            Same(-0.0, divide(-0.0, 2));
            Same(NaN, divide(1, NaN));
        }
    }

    [Fact]
    public void FusedSums()
    {
        foreach (var fma in Fused)
        {
            Same(NaN, fma(Inf, 0.0, 1));
            Same(NaN, fma(-0.0, Inf, 1));
            Same(NaN, fma(Inf, 1, -Inf));
            Same(NaN, fma(-Inf, 1, Inf));
            Same(0.0, fma(0.0, 1, 0.0));
            Same(-0.0, fma(-0.0, 1, -0.0));
            Same(NaN, fma(1, 1, NaN));
            var zero = ReferenceEquals(fma, Fused[^1]) ? -0.0 : 0.0;
            Same(zero, fma(0.0, 1, -0.0));
            Same(zero, fma(2, 3, -6));
        }
    }

    [Fact]
    public void ReciprocalsAndRoots()
    {
        foreach (var reciprocal in new Func<float, float>[]
        {
            CudaFloat.__frcp_rn, CudaFloat.__frcp_rz, CudaFloat.__frcp_ru, CudaFloat.__frcp_rd,
        })
        {
            Same(float.PositiveInfinity, reciprocal(0));
            Same(float.NegativeInfinity, reciprocal(-0f));
            Same(0f, reciprocal(float.PositiveInfinity));
            Same(-0f, reciprocal(float.NegativeInfinity));
            Same(float.NaN, reciprocal(float.NaN));
        }

        foreach (var root in new Func<double, double>[]
        {
            CudaCalls.__dsqrt_rn, CudaCalls.__dsqrt_rz, CudaCalls.__dsqrt_ru, CudaCalls.__dsqrt_rd,
        })
        {
            Same(0.0, root(0.0));
            Same(-0.0, root(-0.0));
            Same(Inf, root(Inf));
            Same(NaN, root(-1));
            Same(NaN, root(NaN));
            Same(3, root(9));
        }

        Same(float.PositiveInfinity, CudaFloat.__frsqrt_rn(0));
        Same(float.NegativeInfinity, CudaFloat.__frsqrt_rn(-0f));
        Same(0f, CudaFloat.__frsqrt_rn(float.PositiveInfinity));
        Same(float.NaN, CudaFloat.__frsqrt_rn(-4));
        Same(0.5f, CudaFloat.__frsqrt_rn(4));
    }
}
