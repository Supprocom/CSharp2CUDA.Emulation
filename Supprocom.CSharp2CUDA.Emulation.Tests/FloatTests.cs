using System.Reflection;
using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>The exact functions of CudaFloat and CudaFloatFtz.</summary>
public sealed class FloatTests
{
    private const float Inf = float.PositiveInfinity;
    private const float NaN = float.NaN;
    private const float Denormal = 1e-40f;

    [Fact]
    public void BothChoicesHaveTheSameMembersAndNoneIsInCuda()
    {
        var plain = Signatures(typeof(CudaFloat));

        Assert.NotEmpty(plain);
        Assert.Equal(plain, Signatures(typeof(CudaFloatFtz)));
        var inCuda = Signatures(typeof(CudaCalls)).Select(WithoutName).ToHashSet(StringComparer.Ordinal);
        Assert.DoesNotContain(plain.Select(WithoutName), inCuda.Contains);
    }

    [Fact]
    public void SpecialValues()
    {
        Same(Inf, CudaFloat.fabsf(-Inf));
        Same(Inf, CudaFloat.fabsf(Inf));
        Same(0f, CudaFloat.fabsf(-0f));
        Same(NaN, CudaFloat.fabsf(NaN));

        Same(NaN, CudaFloat.fmaf(Inf, 0, 1));
        Same(NaN, CudaFloat.fmaf(0, -Inf, 1));
        Same(NaN, CudaFloat.fmaf(Inf, 1, -Inf));
        Same(NaN, CudaFloat.fmaf(-Inf, 1, Inf));
        Same(0f, CudaFloat.fmaf(0, 1, -0f));
        Same(-0f, CudaFloat.fmaf(-0f, 1, -0f));
        Same(0f, CudaFloat.fmaf(2, 3, -6));
        Same(NaN, CudaFloat.fmaf(1, NaN, 1));

        Same(0f, CudaFloat.sqrtf(0));
        Same(-0f, CudaFloat.sqrtf(-0f));
        Same(Inf, CudaFloat.sqrtf(Inf));
        Same(NaN, CudaFloat.sqrtf(-1));
        Same(NaN, CudaFloat.sqrtf(NaN));
        Same(3f, CudaFloat.sqrtf(9));

        foreach (var (x, up, down) in new[]
        {
            (0f, 0f, 0f), (-0f, -0f, -0f), (Inf, Inf, Inf), (-Inf, -Inf, -Inf), (NaN, NaN, NaN), (2.5f, 3f, 2f),
            (-0.5f, -0f, -1f),
        })
        {
            Same(up, CudaFloat.ceilf(x));
            Same(down, CudaFloat.floorf(x));
        }

        Same(0f, CudaFloat.__saturatef(-0f));
        Same(0f, CudaFloat.__saturatef(-3));
        Same(0f, CudaFloat.__saturatef(-Inf));
        Same(1f, CudaFloat.__saturatef(1));
        Same(1f, CudaFloat.__saturatef(Inf));
        Same(0.25f, CudaFloat.__saturatef(0.25f));
        Same(0f, CudaFloat.__saturatef(NaN));

        Same(2.5f, CudaFloat.fdividef(5, 2));
        Same(-Inf, CudaFloat.fdividef(1, -0f));
        Same(NaN, CudaFloat.fdividef(0, 0));
    }

    [Fact]
    public void MaximumAndMinimum()
    {
        foreach (var x in SingleEdges)
        {
            foreach (var y in SingleEdges)
            {
                var large = Larger(x, y);
                var small = -Larger(-x, -y);
                Same(large, CudaFloat.fmaxf(x, y));
                Same(large, CudaFloat.max(x, y));
                Same(small, CudaFloat.fminf(x, y));
                Same(small, CudaFloat.min(x, y));
                Same(Flushed(Larger(Flushed(x), Flushed(y))), CudaFloatFtz.fmaxf(x, y));
                Same(Flushed(Larger(Flushed(x), Flushed(y))), CudaFloatFtz.max(x, y));
                Same(Flushed(-Larger(-Flushed(x), -Flushed(y))), CudaFloatFtz.fminf(x, y));
                Same(Flushed(-Larger(-Flushed(x), -Flushed(y))), CudaFloatFtz.min(x, y));
            }
        }
    }

    [Fact]
    public void FlushToZeroIsFlushedInputsThenFlushedResult()
    {
        var values = SingleEdges.Concat(RandomSingles(51, 2000)).ToArray();
        foreach (var x in values)
        {
            var a = Flushed(x);
            Same(Flushed(CudaFloat.fabsf(a)), CudaFloatFtz.fabsf(x));
            Same(Flushed(CudaFloat.sqrtf(a)), CudaFloatFtz.sqrtf(x));
            Same(CudaFloat.ceilf(a), CudaFloatFtz.ceilf(x));
            Same(CudaFloat.floorf(a), CudaFloatFtz.floorf(x));
            Same(Flushed(CudaFloat.__saturatef(a)), CudaFloatFtz.__saturatef(x));
            foreach (var y in SingleEdges)
            {
                var b = Flushed(y);
                Same(Flushed(CudaFloat.fdividef(a, b)), CudaFloatFtz.fdividef(x, y));
                foreach (var z in new[] { 0f, -0f, 1f, -1e-40f, 1.1754944E-38f, -1.1754944E-38f })
                {
                    Same(Flushed(CudaFloat.fmaf(a, b, Flushed(z))), CudaFloatFtz.fmaf(x, y, z));
                }
            }
        }
    }

    [Fact]
    public void DenormalsBecomeZerosWithTheirSign()
    {
        Same(0f, CudaFloatFtz.fabsf(-Denormal));
        Same(-0f, CudaFloatFtz.sqrtf(-Denormal));
        Same(0f, CudaFloatFtz.ceilf(Denormal));
        Same(1f, CudaFloat.ceilf(Denormal));
        Same(-0f, CudaFloatFtz.floorf(-Denormal));
        Same(-1f, CudaFloat.floorf(-Denormal));
        Same(0f, CudaFloatFtz.__saturatef(Denormal));
        Same(Denormal, CudaFloat.__saturatef(Denormal));
        Same(-Inf, CudaFloatFtz.fdividef(1, -Denormal));
        Same(0f, CudaFloatFtz.fdividef(1.1754944E-38f, 2));
        Same(-0f, CudaFloatFtz.fmaf(1.1754944E-38f, -0.5f, 0));
        Same(0f, CudaFloatFtz.fmaf(Denormal, 1e30f, 0));
        Same(-0f, CudaFloatFtz.fmaxf(-Denormal, -1));
        Same(-0f, CudaFloatFtz.fminf(-Denormal, 1));
    }

    private static float Flushed(float x) => MathF.Abs(x) < 1.1754944E-38f ? MathF.CopySign(0, x) : x;

    private static float Larger(float x, float y)
    {
        if (float.IsNaN(x))
        {
            return y;
        }

        if (float.IsNaN(y))
        {
            return x;
        }

        return x > y || (x == y && !float.IsNegative(x)) ? x : y;
    }

    private static string[] Signatures(Type type) =>
    [
        .. type.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
            .Select(method => $"{method}|{method.GetCustomAttribute<CudaNameAttribute>()?.Name}")
            .Order(StringComparer.Ordinal),
    ];

    // The name and the parameter types, which is what C# chooses a call by.
    private static string WithoutName(string signature)
    {
        var declaration = signature[..signature.IndexOf('|', StringComparison.Ordinal)];
        return declaration[(declaration.IndexOf(' ', StringComparison.Ordinal) + 1)..];
    }
}
