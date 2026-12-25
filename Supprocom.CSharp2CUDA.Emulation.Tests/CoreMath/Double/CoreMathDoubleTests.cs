using System.Globalization;
using Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.CoreMath;

public sealed class CoreMathDoubleTests
{
    private const double NaN = double.NaN, Infinity = double.PositiveInfinity, NegativeInfinity = double.NegativeInfinity;

    // Each line of Data/<name>.txt: the arguments and the result of CORE-MATH's C function, as the bits in hex.
    // The first lines are edge values and the neighbours of the port's thresholds, the rest are CORE-MATH's hard cases.
    // Where a port departs from the C function, its file's header says so, MathTests covers it and the line isn't here.
    [Theory]
    [InlineData("exp")]
    [InlineData("exp2")]
    [InlineData("exp10")]
    [InlineData("expm1")]
    [InlineData("log")]
    [InlineData("log2")]
    [InlineData("log10")]
    [InlineData("log1p")]
    [InlineData("pow")]
    [InlineData("sinh")]
    [InlineData("cosh")]
    [InlineData("tanh")]
    [InlineData("asinh")]
    [InlineData("acosh")]
    [InlineData("atanh")]
    [InlineData("cbrt")]
    [InlineData("hypot")]
    [InlineData("rsqrt")]
    public void GivesTheResultsOfTheCSource(string name)
    {
        var function = Function(name);
        var wrong = new List<string>();
        var count = 0;
        foreach (var line in File.ReadLines(Path.Combine(AppContext.BaseDirectory, "CoreMath", "Double", "Data", name + ".txt")))
        {
            var values = line.Split(' ').Select(t => BitConverter.UInt64BitsToDouble(ulong.Parse(t, NumberStyles.HexNumber, CultureInfo.InvariantCulture))).ToArray();
            var result = function(values[0], values.Length == 3 ? values[1] : 0);
            if (!Same(values[^1], result))
                wrong.Add($"{line}: got {BitConverter.DoubleToUInt64Bits(result):x16}");
            count++;
        }

        Assert.Empty(wrong);
        Assert.InRange(count, 1000, int.MaxValue);
    }

    // The "Returns" lists of CUDA's Math API, group__CUDA__MATH__DOUBLE: function, x, y (0 if it takes one argument), result.
    public static TheoryData<string, double, double, double> ExpSpecialValues => new()
    {
        { "exp", 0.0, 0, 1.0 },
        { "exp", -0.0, 0, 1.0 },
        { "exp", NegativeInfinity, 0, 0.0 },
        { "exp", Infinity, 0, Infinity },
        { "exp", NaN, 0, NaN },
        { "exp2", 0.0, 0, 1.0 },
        { "exp2", -0.0, 0, 1.0 },
        { "exp2", NegativeInfinity, 0, 0.0 },
        { "exp2", Infinity, 0, Infinity },
        { "exp2", NaN, 0, NaN },
        { "exp10", 0.0, 0, 1.0 },
        { "exp10", -0.0, 0, 1.0 },
        { "exp10", NegativeInfinity, 0, 0.0 },
        { "exp10", Infinity, 0, Infinity },
        { "exp10", NaN, 0, NaN },
        { "expm1", 0.0, 0, 0.0 },
        { "expm1", -0.0, 0, -0.0 },
        { "expm1", Infinity, 0, Infinity },
        { "expm1", NegativeInfinity, 0, -1.0 },
        { "expm1", NaN, 0, NaN },
        { "log", 0.0, 0, NegativeInfinity },
        { "log", -0.0, 0, NegativeInfinity },
        { "log", 1.0, 0, 0.0 },
        { "log", -1.0, 0, NaN },
        { "log", NegativeInfinity, 0, NaN },
        { "log", Infinity, 0, Infinity },
        { "log", NaN, 0, NaN },
        { "log2", 0.0, 0, NegativeInfinity },
        { "log2", -0.0, 0, NegativeInfinity },
        { "log2", 1.0, 0, 0.0 },
        { "log2", -1.0, 0, NaN },
        { "log2", NegativeInfinity, 0, NaN },
        { "log2", Infinity, 0, Infinity },
        { "log2", NaN, 0, NaN },
    };

    public static TheoryData<string, double, double, double> Log10SpecialValues => new()
    {
        { "log10", 0.0, 0, NegativeInfinity },
        { "log10", -0.0, 0, NegativeInfinity },
        { "log10", 1.0, 0, 0.0 },
        { "log10", -1.0, 0, NaN },
        { "log10", NegativeInfinity, 0, NaN },
        { "log10", Infinity, 0, Infinity },
        { "log10", NaN, 0, NaN },
        { "log1p", 0.0, 0, 0.0 },
        { "log1p", -0.0, 0, -0.0 },
        { "log1p", -1.0, 0, NegativeInfinity },
        { "log1p", -2.0, 0, NaN },
        { "log1p", NegativeInfinity, 0, NaN },
        { "log1p", Infinity, 0, Infinity },
        { "log1p", NaN, 0, NaN },
    };

    public static TheoryData<string, double, double, double> PowSpecialValues => new()
    {
        { "pow", 0.0, -3.0, Infinity },
        { "pow", 0.0, -2.0, Infinity },
        { "pow", 0.0, -2.5, Infinity },
        { "pow", 0.0, NegativeInfinity, Infinity },
        { "pow", 0.0, 3.0, 0.0 },
        { "pow", 0.0, 2.0, 0.0 },
        { "pow", 0.0, 2.5, 0.0 },
        { "pow", -0.0, -3.0, NegativeInfinity },
        { "pow", -0.0, -2.0, Infinity },
        { "pow", -0.0, -2.5, Infinity },
        { "pow", -0.0, NegativeInfinity, Infinity },
        { "pow", -0.0, 3.0, -0.0 },
        { "pow", -0.0, 2.0, 0.0 },
        { "pow", -0.0, 2.5, 0.0 },
        { "pow", -1.0, Infinity, 1.0 },
        { "pow", -1.0, NegativeInfinity, 1.0 },
        { "pow", 1.0, 5.5, 1.0 },
        { "pow", 1.0, NaN, 1.0 },
        { "pow", 1.0, Infinity, 1.0 },
        { "pow", 2.0, 0.0, 1.0 },
        { "pow", NaN, 0.0, 1.0 },
        { "pow", NaN, -0.0, 1.0 },
        { "pow", NegativeInfinity, 0.0, 1.0 },
        { "pow", -8.0, 0.5, NaN },
        { "pow", -8.0, -1.5, NaN },
        { "pow", 0.5, NegativeInfinity, Infinity },
        { "pow", -0.5, NegativeInfinity, Infinity },
        { "pow", 2.0, NegativeInfinity, 0.0 },
        { "pow", -2.0, NegativeInfinity, 0.0 },
        { "pow", 0.5, Infinity, 0.0 },
        { "pow", -0.5, Infinity, 0.0 },
        { "pow", 2.0, Infinity, Infinity },
        { "pow", -2.0, Infinity, Infinity },
        { "pow", NegativeInfinity, -3.0, -0.0 },
        { "pow", NegativeInfinity, -2.0, 0.0 },
        { "pow", NegativeInfinity, -2.5, 0.0 },
        { "pow", NegativeInfinity, 3.0, NegativeInfinity },
        { "pow", NegativeInfinity, 2.0, Infinity },
        { "pow", NegativeInfinity, 2.5, Infinity },
        { "pow", Infinity, -2.0, 0.0 },
    };

    public static TheoryData<string, double, double, double> PowMoreSpecialValues => new()
    {
        { "pow", Infinity, 2.0, Infinity },
        { "pow", NaN, 1.0, NaN },
        { "pow", 2.0, NaN, NaN },
        { "pow", NaN, NaN, NaN },
        { "sinh", 0.0, 0, 0.0 },
        { "sinh", -0.0, 0, -0.0 },
        { "sinh", Infinity, 0, Infinity },
        { "sinh", NegativeInfinity, 0, NegativeInfinity },
        { "sinh", NaN, 0, NaN },
        { "cosh", 0.0, 0, 1.0 },
        { "cosh", -0.0, 0, 1.0 },
        { "cosh", Infinity, 0, Infinity },
        { "cosh", NegativeInfinity, 0, Infinity },
        { "cosh", NaN, 0, NaN },
        { "tanh", 0.0, 0, 0.0 },
        { "tanh", -0.0, 0, -0.0 },
        { "tanh", Infinity, 0, 1.0 },
        { "tanh", NegativeInfinity, 0, -1.0 },
        { "tanh", NaN, 0, NaN },
        { "asinh", 0.0, 0, 0.0 },
        { "asinh", -0.0, 0, -0.0 },
        { "asinh", Infinity, 0, Infinity },
        { "asinh", NegativeInfinity, 0, NegativeInfinity },
        { "asinh", NaN, 0, NaN },
        { "acosh", 1.0, 0, 0.0 },
        { "acosh", 0.5, 0, NaN },
        { "acosh", 0.0, 0, NaN },
        { "acosh", NegativeInfinity, 0, NaN },
        { "acosh", Infinity, 0, Infinity },
        { "acosh", NaN, 0, NaN },
        { "atanh", 0.0, 0, 0.0 },
        { "atanh", -0.0, 0, -0.0 },
        { "atanh", 1.0, 0, Infinity },
        { "atanh", -1.0, 0, NegativeInfinity },
        { "atanh", 1.5, 0, NaN },
        { "atanh", -1.5, 0, NaN },
        { "atanh", Infinity, 0, NaN },
        { "atanh", NegativeInfinity, 0, NaN },
        { "atanh", NaN, 0, NaN },
    };

    public static TheoryData<string, double, double, double> CbrtSpecialValues => new()
    {
        { "cbrt", 0.0, 0, 0.0 },
        { "cbrt", -0.0, 0, -0.0 },
        { "cbrt", Infinity, 0, Infinity },
        { "cbrt", NegativeInfinity, 0, NegativeInfinity },
        { "cbrt", NaN, 0, NaN },
        { "hypot", 3.0, 4.0, 5.0 },
        { "hypot", 4.0, 3.0, 5.0 },
        { "hypot", 3.0, -4.0, 5.0 },
        { "hypot", -3.0, 0.0, 3.0 },
        { "hypot", -3.0, -0.0, 3.0 },
        { "hypot", -0.0, -0.0, 0.0 },
        { "hypot", Infinity, NaN, Infinity },
        { "hypot", NaN, Infinity, Infinity },
        { "hypot", NegativeInfinity, NaN, Infinity },
        { "hypot", NaN, NegativeInfinity, Infinity },
        { "hypot", Infinity, 1.0, Infinity },
        { "hypot", NaN, 1.0, NaN },
        { "hypot", 1.0, NaN, NaN },
        { "hypot", NaN, NaN, NaN },
        { "rsqrt", 0.0, 0, Infinity },
        { "rsqrt", -0.0, 0, NegativeInfinity },
        { "rsqrt", Infinity, 0, 0.0 },
        { "rsqrt", -1.0, 0, NaN },
        { "rsqrt", NegativeInfinity, 0, NaN },
        { "rsqrt", NaN, 0, NaN },
    };
    [Theory]
    [MemberData(nameof(ExpSpecialValues))]
    [MemberData(nameof(Log10SpecialValues))]
    [MemberData(nameof(PowSpecialValues))]
    [MemberData(nameof(PowMoreSpecialValues))]
    [MemberData(nameof(CbrtSpecialValues))]
    public void GivesCudasSpecialValues(string name, double x, double y, double expected) => AssertSame(expected, Function(name)(x, y));

    // .NET's functions come from another implementation, so they show that the results are those of the right function.
    [Theory]
    [InlineData("exp", 1)]
    [InlineData("exp2", 1)]
    [InlineData("exp10", 1)]
    [InlineData("expm1", 3)]
    [InlineData("log", 1)]
    [InlineData("log2", 1)]
    [InlineData("log10", 2)]
    [InlineData("log1p", 3)]
    [InlineData("pow", 1)]
    [InlineData("sinh", 2)]
    [InlineData("cosh", 2)]
    [InlineData("tanh", 3)]
    [InlineData("asinh", 3)]
    [InlineData("acosh", 3)]
    [InlineData("atanh", 3)]
    [InlineData("cbrt", 3)]
    [InlineData("hypot", 1)]
    [InlineData("rsqrt", 1)]
    public void IsCloseToDotNet(string name, long ulps)
    {
        var function = Function(name);
        var reference = Reference(name);
        var worst = 0L;
        foreach (var (x, y) in Arguments(name, 100_000))
        {
            double expected = reference(x, y), result = function(x, y);
            if (!Same(expected, result))
                worst = Math.Max(worst, Math.Abs(Ordinal(expected) - Ordinal(result)));
        }

        Assert.InRange(worst, 0, ulps);
    }

    private static Func<double, double, double> Function(string name) => name switch
    {
        "exp" => (x, _) => CoreMathExp.Exp(x),
        "exp2" => (x, _) => CoreMathExp2.Exp2(x),
        "exp10" => (x, _) => CoreMathExp10.Exp10(x),
        "expm1" => (x, _) => CoreMathExpm1.Expm1(x),
        "log" => (x, _) => CoreMathLog.Log(x),
        "log2" => (x, _) => CoreMathLog2.Log2(x),
        "log10" => (x, _) => CoreMathLog10.Log10(x),
        "log1p" => (x, _) => CoreMathLog1P.Log1P(x),
        "pow" => CoreMathPow.Pow,
        "sinh" => (x, _) => CoreMathSinh.Sinh(x),
        "cosh" => (x, _) => CoreMathCosh.Cosh(x),
        "tanh" => (x, _) => CoreMathTanh.Tanh(x),
        "asinh" => (x, _) => CoreMathAsinh.Asinh(x),
        "acosh" => (x, _) => CoreMathAcosh.Acosh(x),
        "atanh" => (x, _) => CoreMathAtanh.Atanh(x),
        "cbrt" => (x, _) => CoreMathCbrt.Cbrt(x),
        "hypot" => CoreMathHypot.Hypot,
        "rsqrt" => (x, _) => CoreMathRsqrt.Rsqrt(x),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
    };

    private static Func<double, double, double> Reference(string name) => name switch
    {
        "exp" => (x, _) => Math.Exp(x),
        "exp2" => (x, _) => double.Exp2(x),
        "exp10" => (x, _) => double.Exp10(x),
        "expm1" => (x, _) => Expm1ByLog(x),
        "log" => (x, _) => Math.Log(x),
        "log2" => (x, _) => Math.Log2(x),
        "log10" => (x, _) => Math.Log10(x),
        "log1p" => (x, _) => Log1PByLog(x),
        "pow" => (x, y) => Math.Pow(x, y),
        "sinh" => (x, _) => Math.Sinh(x),
        "cosh" => (x, _) => Math.Cosh(x),
        "tanh" => (x, _) => Math.Tanh(x),
        "asinh" => (x, _) => Math.Asinh(x),
        "acosh" => (x, _) => Math.Acosh(x),
        "atanh" => (x, _) => Math.Atanh(x),
        "cbrt" => (x, _) => Math.Cbrt(x),
        "hypot" => (x, y) => double.Hypot(x, y),
        "rsqrt" => (x, _) => 1 / Math.Sqrt(x),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
    };

    private static IEnumerable<(double X, double Y)> Arguments(string name, int count)
    {
        using var random = Inputs.Random(3, 3 * count).GetEnumerator();
        for (var i = 0; i < count; i++)
        {
            ulong a = Next(random), b = Next(random), c = Next(random);
            yield return name switch
            {
                "exp" => (c & 1) == 0 ? (Uniform(a, -745.2, 709.8), 0) : (Signed(b, Magnitude(a, -60, 10)), 0),
                "exp2" => (c & 1) == 0 ? (Uniform(a, -1075, 1024), 0) : (Signed(b, Magnitude(a, -60, 11)), 0),
                "exp10" => (c & 1) == 0 ? (Uniform(a, -323.7, 308.3), 0) : (Signed(b, Magnitude(a, -60, 9)), 0),
                "expm1" => (c & 1) == 0 ? (Uniform(a, -40, 709), 0) : (Signed(b, Magnitude(a, -60, 6)), 0),
                "log" => (c & 1) == 0 ? (Magnitude(a, -1022, 1023), 0) : (Magnitude(a, -3, 3), 0),
                "log2" => (c & 1) == 0 ? (Magnitude(a, -1022, 1023), 0) : (Magnitude(a, -3, 3), 0),
                "log10" => (c & 1) == 0 ? (Magnitude(a, -1022, 1023), 0) : (Magnitude(a, -3, 3), 0),
                "log1p" => (c & 1) == 0 ? (Magnitude(a, -60, 1023), 0) : (-Magnitude(a, -60, -1), 0),
                "pow" => (c % 4) switch
                {
                    0 => (Magnitude(a, -20, 20), Uniform(b, -40, 40)),
                    1 => (Signed(b, Magnitude(a, -20, 20)), (int)((b >> 1) % 80) - 40),
                    2 => (1 + Signed(c >> 2, Magnitude(a, -40, -4)), Signed(c >> 3, Magnitude(b, 0, 40))),
                    _ => (Magnitude(a, -300, 300), Uniform(b, -4, 4)),
                },
                "sinh" => (c & 1) == 0 ? (Uniform(a, -710.4, 710.4), 0) : (Signed(b, Magnitude(a, -30, 10)), 0),
                "cosh" => (c & 1) == 0 ? (Uniform(a, -710.4, 710.4), 0) : (Signed(b, Magnitude(a, -30, 10)), 0),
                "tanh" => (c & 1) == 0 ? (Uniform(a, -20, 20), 0) : (Signed(b, Magnitude(a, -30, 5)), 0),
                "asinh" => (c & 1) == 0 ? (Signed(b, Magnitude(a, -30, 1023)), 0) : (Uniform(a, -4, 4), 0),
                "acosh" => (c & 1) == 0 ? (Magnitude(a, 0, 1023), 0) : (1 + Magnitude(a, -52, 4), 0),
                "atanh" => (c & 1) == 0 ? (Uniform(a, -1, 1), 0) : (Signed(b, Magnitude(a, -30, -1)), 0),
                "cbrt" => (c & 1) == 0 ? (Signed(b, Magnitude(a, -1022, 1023)), 0) : (Uniform(a, -100, 100), 0),
                "hypot" => (c & 1) == 0 ? (Signed(c >> 1, Magnitude(a, -30, 30)), Signed(c >> 2, Magnitude(b, -30, 30))) : (Magnitude(a, -1022, 1023), Magnitude(b, -1022, 1023)),
                "rsqrt" => (c & 1) == 0 ? (Magnitude(a, -1022, 1023), 0) : (Uniform(a, 0, 100), 0),
                _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such function."),
            };
        }
    }


    // .NET's ExpM1 is Exp(x) - 1, which is far off near zero. Kahan's quotient cancels the rounding error of Exp(x).
    private static double Expm1ByLog(double x)
    {
        var u = Math.Exp(x);
        if (u == 1)
            return x;
        return u - 1 == -1 ? -1 : (u - 1) * (x / Math.Log(u));
    }

    // .NET's LogP1 is Log(x + 1), which is far off near zero. The quotient cancels the rounding error of 1 + x.
    private static double Log1PByLog(double x)
    {
        var u = 1 + x;
        return u == 1 ? x : Math.Log(u) * (x / (u - 1));
    }
    private static ulong Next(IEnumerator<ulong> random) => random.MoveNext() ? random.Current : throw new InvalidOperationException("Too few random numbers.");

    private static double Uniform(ulong random, double low, double high) => low + ((high - low) * (random >> 11) / (1UL << 53));

    // A magnitude between 2^low and 2^high, spread evenly over the binary exponents.
    private static double Magnitude(ulong random, int low, int high) =>
        Math.ScaleB(1 + ((double)(random & 0xFFFFFFFFFFFFF) / (1UL << 52)), low + (int)((random >> 52) % (ulong)(high - low)));

    private static double Signed(ulong random, double value) => (random & 1) == 0 ? value : -value;

    // Adjacent doubles have adjacent ordinals.
    private static long Ordinal(double value)
    {
        var bits = BitConverter.DoubleToInt64Bits(value);
        return bits >= 0 ? bits : -(bits & long.MaxValue);
    }

    private static bool Same(double expected, double result) =>
        double.IsNaN(expected) ? double.IsNaN(result) : BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(result);

    private static void AssertSame(double expected, double result) => Assert.True(Same(expected, result), $"Expected {expected:R}, got {result:R}.");
}
