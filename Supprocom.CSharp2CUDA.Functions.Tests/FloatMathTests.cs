using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// The public float functions in both classes: each line of the Math API's "Returns" lists, one ordinary argument
/// whose value, from .NET's own library as an independent reference, tells the functions apart, and what
/// -ftz=true changes. The ports have their own tests of correct rounding.
/// </summary>
public sealed class FloatMathTests
{
    private const float Inf = float.PositiveInfinity;
    private const float NaN = float.NaN;
    private const float Pi = MathF.PI;
    private static readonly float Denormal = BitConverter.UInt32BitsToSingle(0x00000123);
    private static readonly float[] QuietAndSignaling = [float.NaN, BitConverter.UInt32BitsToSingle(0x7F800001)];

    private delegate void Two(float x, out float first, out float second);

    [Fact]
    public void EachMemberCallsItsOwnFunction()
    {
        const float x = 0.3f;
        Near(MathF.Exp(x), CudaFloat.expf(x), CudaFloat.__expf(x));
        Near(MathF.Pow(2, x), CudaFloat.exp2f(x));
        Near(MathF.Pow(10, x), CudaFloat.exp10f(x), CudaFloat.__exp10f(x));
        Near(MathF.Exp(1) - 1, CudaFloat.expm1f(1));
        Near(MathF.Log(x), CudaFloat.logf(x), CudaFloat.__logf(x));
        Near(MathF.Log2(x), CudaFloat.log2f(x), CudaFloat.__log2f(x));
        Near(MathF.Log10(x), CudaFloat.log10f(x), CudaFloat.__log10f(x));
        Near(MathF.Log(2), CudaFloat.log1pf(1));
        Near(MathF.Pow(x, 0.7f), CudaFloat.powf(x, 0.7f), CudaFloat.__powf(x, 0.7f));
        Near(MathF.Cbrt(x), CudaFloat.cbrtf(x));
        Near(float.Hypot(x, 0.7f), CudaFloat.hypotf(x, 0.7f));
    }

    [Fact]
    public void EachTrigonometricAndHyperbolicCallsItsOwnFunction()
    {
        const float x = 0.3f;
        Near(MathF.Sin(x), CudaFloat.sinf(x), CudaFloat.__sinf(x));
        Near(MathF.Cos(x), CudaFloat.cosf(x), CudaFloat.__cosf(x));
        Near(MathF.Tan(x), CudaFloat.tanf(x), CudaFloat.__tanf(x));
        Near(MathF.Asin(x), CudaFloat.asinf(x));
        Near(MathF.Acos(x), CudaFloat.acosf(x));
        Near(MathF.Atan(x), CudaFloat.atanf(x));
        Near(MathF.Atan2(x, 0.7f), CudaFloat.atan2f(x, 0.7f));
        Near(MathF.Sinh(x), CudaFloat.sinhf(x));
        Near(MathF.Cosh(x), CudaFloat.coshf(x));
        Near(MathF.Tanh(x), CudaFloat.tanhf(x), CudaFloat.__tanhf(x));
        Near(MathF.Asinh(x), CudaFloat.asinhf(x));
        Near(MathF.Acosh(1.5f), CudaFloat.acoshf(1.5f));
        Near(MathF.Atanh(x), CudaFloat.atanhf(x));
        Near(1 / MathF.Sqrt(x), CudaFloat.rsqrtf(x));
        Near((float)Math.Sin(Math.PI * x), CudaFloat.sinpif(x));
        Near((float)Math.Cos(Math.PI * x), CudaFloat.cospif(x));
        Near((float)Math.Sin(2 * Math.PI * x), CudaFloat.__sin2pif(x));
        Near((float)Math.Cos(2 * Math.PI * x), CudaFloat.__cos2pif(x));
        Near(x / 0.7f, CudaFloat.__fdividef(x, 0.7f));

    }

    [Fact]
    public void ErrorGammaPairsAndFusedMultiplyAdd()
    {
        const float x = 0.3f;

        // .NET has no error or gamma function: published values at 0.5 and, for gamma, 4! = 24.
        Near(0.5204998778f, CudaFloat.erff(0.5f));
        Near(0.4795001222f, CudaFloat.erfcf(0.5f));
        Near(24, CudaFloat.tgammaf(5));
        Near(MathF.Log(24), CudaFloat.lgammaf(5));

        Pairs((CudaFloat.sincosf, CudaFloat.sinf, CudaFloat.cosf), (CudaFloat.sincospif, CudaFloat.sinpif, CudaFloat.cospif));
        Pairs((CudaFloat.__sincosf, CudaFloat.__sinf, CudaFloat.__cosf), (CudaFloat.__sincos2pif, CudaFloat.__sin2pif, CudaFloat.__cos2pif));
        Pairs((CudaFloatFtz.sincosf, CudaFloatFtz.sinf, CudaFloatFtz.cosf), (CudaFloatFtz.sincospif, CudaFloatFtz.sinpif, CudaFloatFtz.cospif));
        Pairs((CudaFloatFtz.__sincosf, CudaFloatFtz.__sinf, CudaFloatFtz.__cosf), (CudaFloatFtz.__sincos2pif, CudaFloatFtz.__sin2pif, CudaFloatFtz.__cos2pif));

        Assert.Equal(CudaFloat.__fmaf_rn(x, x, -0.09f), CudaCalls.__fmaf_ieee_rn(x, x, -0.09f));
        Assert.Equal(CudaFloat.__fmaf_rz(x, x, x), CudaCalls.__fmaf_ieee_rz(x, x, x));
        Assert.Equal(CudaFloat.__fmaf_ru(x, x, x), CudaCalls.__fmaf_ieee_ru(x, x, x));
        Assert.Equal(CudaFloat.__fmaf_rd(x, x, x), CudaCalls.__fmaf_ieee_rd(x, x, x));
        Assert.Equal(Denormal, CudaCalls.__fmaf_ieee_rn(Denormal, 1, 0));
    }

    [Fact]
    public void TheReturnsListsOfTheMathApi()
    {
        foreach (var ftz in (bool[])[false, true])
        {
            Exponentials(ftz);
            Logarithms(ftz);
            Trigonometry(ftz);
            HyperbolicsRootsAndSpecialFunctions(ftz);
        }
    }

    [Fact]
    public void ArcTangentOfTwoArguments()
    {
        (float Y, float X, float Result)[] lines =
        [
            (0, -0.0f, Pi), (-0.0f, -0.0f, -Pi), (0, 0, 0), (-0.0f, 0, -0.0f), (0, -2, Pi), (-0.0f, -2, -Pi),
            (0, 2, 0), (-0.0f, 2, -0.0f), (-2, 0, -Pi / 2), (-2, -0.0f, -Pi / 2), (2, 0, Pi / 2), (2, -0.0f, Pi / 2),
            (2, -Inf, Pi), (-2, -Inf, -Pi), (2, Inf, 0), (-2, Inf, -0.0f), (Inf, 2, Pi / 2), (-Inf, 2, -Pi / 2),
            (Inf, -Inf, 3 * Pi / 4), (-Inf, -Inf, -3 * Pi / 4), (Inf, Inf, Pi / 4), (-Inf, Inf, -Pi / 4),
            (NaN, 1, NaN), (1, NaN, NaN), (NaN, NaN, NaN), (NaN, Inf, NaN), (Inf, NaN, NaN),
        ];
        foreach (var (y, x, expected) in lines)
        {
            Same(expected, CudaFloat.atan2f(y, x), $"atan2f({y:R}, {x:R})");
            Same(expected, CudaFloatFtz.atan2f(y, x), $"ftz atan2f({y:R}, {x:R})");
        }
    }

    [Fact]
    public void Powers()
    {
        // (x, y, result), in the order of the list. -3 and 3 are odd integers; -2, 2 and 0.5 aren't.
        (float X, float Y, float Result)[] lines =
        [
            (0, -3, Inf), (-0.0f, -3, -Inf), (0, -2, Inf), (-0.0f, -2, Inf), (-0.0f, -0.5f, Inf),
            (0, 3, 0), (-0.0f, 3, -0.0f), (0, 2, 0), (-0.0f, 2, 0), (-0.0f, 0.5f, 0),
            (-1, Inf, 1), (-1, -Inf, 1), (1, 7.5f, 1), (1, -Inf, 1), (7.5f, 0, 1), (-Inf, -0.0f, 1),
            (-2, 0.5f, NaN), (0.5f, -Inf, Inf), (-0.5f, -Inf, Inf), (2, -Inf, 0), (-2, -Inf, 0),
            (0.5f, Inf, 0), (-0.5f, Inf, 0), (2, Inf, Inf), (-2, Inf, Inf),
            (-Inf, -3, -0.0f), (-Inf, -2, 0), (-Inf, 3, -Inf), (-Inf, 2, Inf), (Inf, -2, 0), (Inf, 2, Inf),
            (NaN, 1, NaN), (2, NaN, NaN), (NaN, NaN, NaN),
        ];
        foreach (var (x, y, expected) in lines)
        {
            Same(expected, CudaFloat.powf(x, y), $"powf({x:R}, {y:R})");
            Same(expected, CudaFloatFtz.powf(x, y), $"ftz powf({x:R}, {y:R})");
        }

        // "Even a NaN": a quiet one and a signaling one.
        foreach (var nan in QuietAndSignaling)
        {
            Same(1, CudaFloat.powf(1, nan), "powf(1, NaN)");
            Same(1, CudaFloat.powf(nan, 0), "powf(NaN, 0)");
            Same(1, CudaFloat.powf(nan, -0.0f), "powf(NaN, -0)");
            Same(NaN, CudaFloat.powf(2, nan), "powf(2, NaN)");
            Same(NaN, CudaFloat.powf(nan, 2), "powf(NaN, 2)");
            foreach (var infinity in (float[])[Inf, -Inf])
            {
                Same(Inf, CudaFloat.hypotf(infinity, nan), "hypotf(inf, NaN)");
                Same(Inf, CudaFloat.hypotf(nan, infinity), "hypotf(NaN, inf)");
            }

            Same(NaN, CudaFloat.hypotf(nan, 1), "hypotf(NaN, 1)");
        }

        foreach (var (x, y) in ((float X, float Y)[])[(3, 4), (1e30f, 3e-30f), (0.1f, 0.7f)])
        {
            var length = CudaFloat.hypotf(x, y);
            Assert.Equal((length, length), (CudaFloat.hypotf(y, x), CudaFloat.hypotf(x, -y)));
        }

        Same(2.5f, CudaFloat.hypotf(-2.5f, 0), "hypotf(-2.5, 0)");
        Same(2.5f, CudaFloat.hypotf(-2.5f, -0.0f), "hypotf(-2.5, -0)");
    }

    [Fact]
    public void TheFastPowerFollowsItsDerivation()
    {
        Same(8, CudaFloat.__powf(2, 3), "__powf(2, 3)");

        // log2f of a negative number is a NaN, whatever y is; 0 times the logarithm of 0, -infinity, is one too.
        Same(NaN, CudaFloat.__powf(-2, 2), "__powf(-2, 2)");
        Same(NaN, CudaFloat.__powf(0, 0), "__powf(0, 0)");
        Same(NaN, CudaFloat.__powf(1, Inf), "__powf(1, inf)");
        Same(0, CudaFloat.__powf(0, 2), "__powf(0, 2)");
        Same(CudaFloat.exp2f(30.5f * CudaFloat.log2f(3.3f)), CudaFloat.__powf(3.3f, 30.5f), "__powf(3.3, 30.5)");
        Same(CudaFloatFtz.__powf(0, 2), CudaFloatFtz.__powf(Denormal, 2), "ftz __powf(denormal, 2)");
    }

    [Fact]
    public void TheFastQuotientForHugeDivisors()
    {
        var huge = MathF.ScaleB(1.5f, 126);
        var top = MathF.ScaleB(1, 126);
        foreach (var divisor in (float[])[huge, -huge, float.MaxValue, MathF.BitIncrement(top)])
        {
            Same(NaN, CudaFloat.__fdividef(Inf, divisor), "inf / huge");
            Same(NaN, CudaFloat.__fdividef(-Inf, divisor), "-inf / huge");
            Same(NaN, CudaFloat.__fdividef(NaN, divisor), "NaN / huge");
            Same(MathF.CopySign(0, divisor), CudaFloat.__fdividef(float.MaxValue, divisor), "finite / huge");
            Same(MathF.CopySign(0, -divisor), CudaFloat.__fdividef(-3, divisor), "-3 / huge");
        }

        // At 2^126 and at infinity the quotient is the ordinary one.
        Same(4 / top, CudaFloat.__fdividef(4, top), "4 / 2^126");
        Same(0, CudaFloat.__fdividef(4, Inf), "4 / inf");
        Same(Inf, CudaFloat.__fdividef(Inf, 2), "inf / 2");
        Same(NaN, CudaFloat.__fdividef(1, NaN), "1 / NaN");
        Same(Inf, CudaFloatFtz.__fdividef(1, Denormal), "ftz 1 / denormal");
    }

    [Fact]
    public void TwicePiTimesAHugeNumberHasNoFraction()
    {
        foreach (var x in (float[])[MathF.ScaleB(1, 127), float.MaxValue])
        {
            Same(0, CudaFloat.__sin2pif(x), "__sin2pif(huge)");
            Same(-0.0f, CudaFloat.__sin2pif(-x), "__sin2pif(-huge)");
            Same(1, CudaFloat.__cos2pif(x), "__cos2pif(huge)");
            Same(1, CudaFloat.__cos2pif(-x), "__cos2pif(-huge)");
        }
    }

    [Fact]
    public void TheFastSinesFlushDenormalsWhateverFtzSays()
    {
        Same(0, CudaFloat.__sinf(Denormal), "__sinf");
        Same(-0.0f, CudaFloat.__sinf(-Denormal), "__sinf");
        Same(0, CudaFloat.__tanf(Denormal), "__tanf");
        Same(0, CudaFloat.__sin2pif(Denormal), "__sin2pif");
        CudaFloat.__sincosf(-Denormal, out var sine, out var cosine);
        Same(-0.0f, sine, "__sincosf sine");
        Same(1, cosine, "__sincosf cosine");
        CudaFloat.__sincos2pif(Denormal, out sine, out cosine);
        Same(0, sine, "__sincos2pif sine");

        // The ordinary functions keep them, and so does __tanhf.
        Same(Denormal, CudaFloat.sinf(Denormal), "sinf");
        Same(Denormal, CudaFloat.__tanhf(Denormal), "__tanhf");
    }

    [Fact]
    public void FtzFlushesTheInputsAndTheResult()
    {
        Same(0, CudaFloatFtz.sinf(Denormal), "ftz sinf");
        Same(-Inf, CudaFloatFtz.logf(Denormal), "ftz logf");
        Same(0, CudaFloatFtz.expf(-100), "ftz expf");
        Assert.True(float.IsSubnormal(CudaFloat.expf(-100)));
        Same(0, CudaFloatFtz.__tanhf(Denormal), "ftz __tanhf");

        float[] inputs = [0, -0.0f, Denormal, -Denormal, 1e-38f, -1e-38f, 0.5f, -0.5f, 1, 3, -30, -90, -100, 100, Inf, -Inf, NaN];
        var compared = 0;
        foreach (var method in typeof(CudaFloat).GetMethods().Where(Listed))
        {
            var parameters = method.GetParameters();
            if (parameters.Any(p => p.ParameterType != typeof(float)) || method.ReturnType != typeof(float))
            {
                continue;
            }

            var flushing = typeof(CudaFloatFtz).GetMethod(method.Name, [.. parameters.Select(p => p.ParameterType)])!;
            foreach (var x in inputs)
            {
                foreach (var y in parameters.Length == 1 ? [x] : inputs)
                {
                    float[] given = parameters.Length == 1 ? [x] : [x, y];

                    // __powf also flushes the product inside it; its own test covers that.
                    var expected = Flush((float)method.Invoke(null, [.. given.Select(a => (object)Flush(a))])!);
                    Same(expected, (float)flushing.Invoke(null, [.. given.Select(a => (object)a)])!, $"ftz {method.Name}({x:R}, {y:R})");
                    compared++;
                }
            }
        }

        Assert.True(compared > 1000);
    }

    private static bool Listed(MethodInfo method) =>
        method.GetCustomAttribute<CudaNameAttribute>()?.Name is { } name && Names.Contains(name, StringComparer.Ordinal);

    private static readonly string[] Names =
    [
        "expf", "exp2f", "exp10f", "expm1f", "logf", "log2f", "log10f", "log1pf", "powf", "cbrtf", "hypotf", "sinf",
        "cosf", "tanf", "asinf", "acosf", "atanf", "atan2f", "sinhf", "coshf", "tanhf", "asinhf", "acoshf", "atanhf",
        "erff", "erfcf", "tgammaf", "lgammaf", "rsqrtf", "sinpif", "cospif", "__expf", "__exp10f", "__logf", "__log2f",
        "__log10f", "__sinf", "__cosf", "__sin2pif", "__cos2pif", "__tanf", "__fdividef",
    ];

    private static float Flush(float x) => float.IsSubnormal(x) ? MathF.CopySign(0, x) : x;

    private static void Exponentials(bool ftz)
    {
        foreach (var name in (string[])["expf", "exp2f", "exp10f", "__expf", "__exp10f"])
        {
            Returns(ftz, name, (0, 1), (-0.0f, 1), (-Inf, 0), (Inf, Inf), (NaN, NaN));
        }

        Returns(ftz, "expm1f", (0, 0), (-0.0f, -0.0f), (-Inf, -1), (Inf, Inf), (NaN, NaN));
    }

    private static void Logarithms(bool ftz)
    {
        foreach (var name in (string[])["logf", "log2f", "log10f", "__logf", "__log2f", "__log10f"])
        {
            Returns(ftz, name, (0, -Inf), (-0.0f, -Inf), (1, 0), (-1, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        }

        Returns(ftz, "log1pf", (0, 0), (-0.0f, -0.0f), (-1, -Inf), (MathF.BitDecrement(-1), NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
    }

    private static void Trigonometry(bool ftz)
    {
        foreach (var name in (string[])["sinf", "tanf", "sinpif", "__sinf", "__tanf", "__sin2pif"])
        {
            Returns(ftz, name, (0, 0), (-0.0f, -0.0f), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        }

        foreach (var name in (string[])["cosf", "cospif", "__cosf", "__cos2pif"])
        {
            Returns(ftz, name, (0, 1), (-0.0f, 1), (Inf, NaN), (-Inf, NaN), (NaN, NaN));
        }

        Returns(ftz, "asinf", (0, 0), (-0.0f, -0.0f), (1, Pi / 2), (-1, -Pi / 2), (MathF.BitIncrement(1), NaN), (-2, NaN), (Inf, NaN), (NaN, NaN));
        Returns(ftz, "acosf", (1, 0), (-1, Pi), (MathF.BitIncrement(1), NaN), (-2, NaN), (-Inf, NaN), (NaN, NaN));
        Returns(ftz, "atanf", (0, 0), (-0.0f, -0.0f), (Inf, Pi / 2), (-Inf, -Pi / 2), (NaN, NaN));
    }

    private static void HyperbolicsRootsAndSpecialFunctions(bool ftz)
    {
        Returns(ftz, "sinhf", (0, 0), (-0.0f, -0.0f), (Inf, Inf), (-Inf, -Inf), (NaN, NaN));
        Returns(ftz, "coshf", (0, 1), (-0.0f, 1), (Inf, Inf), (-Inf, Inf), (NaN, NaN));
        Returns(ftz, "tanhf", (0, 0), (-0.0f, -0.0f), (Inf, 1), (-Inf, -1), (NaN, NaN));
        Returns(ftz, "__tanhf", (0, 0), (-0.0f, -0.0f), (Inf, 1), (-Inf, -1), (NaN, NaN));
        Returns(ftz, "asinhf", (0, 0), (-0.0f, -0.0f), (Inf, Inf), (-Inf, -Inf), (NaN, NaN));
        Returns(ftz, "acoshf", (1, 0), (MathF.BitDecrement(1), NaN), (0, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        Returns(ftz, "atanhf", (0, 0), (-0.0f, -0.0f), (1, Inf), (-1, -Inf), (MathF.BitIncrement(1), NaN), (-2, NaN), (Inf, NaN), (NaN, NaN));
        Returns(ftz, "cbrtf", (0, 0), (-0.0f, -0.0f), (Inf, Inf), (-Inf, -Inf), (NaN, NaN), (-8, -2));
        Returns(ftz, "rsqrtf", (Inf, 0), (0, Inf), (-0.0f, -Inf), (-1, NaN), (-Inf, NaN), (NaN, NaN), (0.25f, 2));
        Returns(ftz, "erff", (0, 0), (-0.0f, -0.0f), (Inf, 1), (-Inf, -1), (NaN, NaN));
        Returns(ftz, "erfcf", (-Inf, 2), (Inf, 0), (NaN, NaN));
        Returns(ftz, "tgammaf", (0, Inf), (-0.0f, -Inf), (-1, NaN), (-2, NaN), (-1e30f, NaN), (-Inf, NaN), (Inf, Inf), (NaN, NaN));
        Returns(ftz, "lgammaf", (1, 0), (2, 0), (0, Inf), (-0.0f, Inf), (-1, Inf), (-2, Inf), (-1e30f, Inf), (-Inf, Inf), (Inf, Inf), (NaN, NaN));
    }

    private static void Returns(bool ftz, string name, params ReadOnlySpan<(float X, float Result)> lines)
    {
        var function = (ftz ? typeof(CudaFloatFtz) : typeof(CudaFloat)).GetMethod(name, [typeof(float)])!
            .CreateDelegate<Func<float, float>>();
        foreach (var (x, expected) in lines)
        {
            Same(expected, function(x), $"{(ftz ? "ftz " : string.Empty)}{name}({x:R})");
        }
    }

    private static void Pairs(params ReadOnlySpan<(Two Both, Func<float, float> First, Func<float, float> Second)> pairs)
    {
        foreach (var (both, first, second) in pairs)
        {
            foreach (var x in (float[])[0.3f, -2.5f, Denormal, -100])
            {
                both(x, out var one, out var other);
                Same(first(x), one, $"first of {both.Method.Name}({x:R})");
                Same(second(x), other, $"second of {both.Method.Name}({x:R})");
            }
        }
    }

    // The same bits, the sign of a zero included; for NaN, any NaN.
    private static void Same(float expected, float actual, string call)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{call} = {actual:R}");
        }
        else
        {
            Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual), $"{call} = {actual:R}, not {expected:R}");
        }
    }

    private static void Near(float expected, params ReadOnlySpan<float> actual)
    {
        foreach (ref readonly var value in actual)
        {
            Assert.Equal(expected, value, 1e-6f * MathF.Max(1, MathF.Abs(expected)));
        }
    }
}
