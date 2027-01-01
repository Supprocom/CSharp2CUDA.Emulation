using System.Globalization;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

// The lines of Data/gen_trans.py: a name, the arguments and the correctly rounded result. 1,000 random arguments per
// function and, where CORE-MATH has a binary128 version, 2,000 of its hard cases.
public sealed class Float128FunctionDataTests
{
    private static readonly Dictionary<string, Func<__float128, __float128>> Functions = new(StringComparer.Ordinal)
    {
        ["exp"] = __nv_fp128_exp,
        ["exp2"] = __nv_fp128_exp2,
        ["exp10"] = __nv_fp128_exp10,
        ["expm1"] = __nv_fp128_expm1,
        ["log"] = __nv_fp128_log,
        ["log2"] = __nv_fp128_log2,
        ["log10"] = __nv_fp128_log10,
        ["log1p"] = __nv_fp128_log1p,
        ["sin"] = __nv_fp128_sin,
        ["cos"] = __nv_fp128_cos,
        ["tan"] = __nv_fp128_tan,
        ["asin"] = __nv_fp128_asin,
        ["acos"] = __nv_fp128_acos,
        ["atan"] = __nv_fp128_atan,
        ["sinh"] = __nv_fp128_sinh,
        ["cosh"] = __nv_fp128_cosh,
        ["tanh"] = __nv_fp128_tanh,
        ["asinh"] = __nv_fp128_asinh,
        ["acosh"] = __nv_fp128_acosh,
        ["atanh"] = __nv_fp128_atanh,
    };

    [Theory]
    [InlineData("fp128_explog.txt", 19000)]
    [InlineData("fp128_trig.txt", 18000)]
    [InlineData("fp128_hyp.txt", 9000)]
    public void EveryLineGivesTheCorrectlyRoundedResult(string file, int lines)
    {
        var read = File.ReadAllLines(Path.Combine(AppContext.BaseDirectory, "Data", file));
        Assert.Equal(lines, read.Length);
        var wrong = read.AsParallel().WithDegreeOfParallelism(2).Select(Compare).Where(text => text is not null).ToList();
        Assert.True(wrong.Count == 0, $"{wrong.Count} wrong:{Environment.NewLine}{string.Join(Environment.NewLine, wrong.Take(20))}");
    }

    // What is wrong with the line, or null.
    private static string? Compare(string line)
    {
        var parts = line.Split(' ');
        var bits = parts.Skip(1).Select(hex => UInt128.Parse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture)).ToArray();
        var x = __float128.FromBits(bits[0]);
        var actual = parts[0] switch
        {
            "pow" => __nv_fp128_pow(x, __float128.FromBits(bits[1])),
            "hypot" => __nv_fp128_hypot(x, __float128.FromBits(bits[1])),
            var name => Functions[name](x),
        };
        bool same = IsNaN(bits[^1]) ? IsNaN(actual.ToBits()) : actual.ToBits() == bits[^1];
        return same ? null : $"{line}, got {actual.ToBits().ToString("x32", CultureInfo.InvariantCulture)}";
    }

    private static bool IsNaN(UInt128 bits) => (bits & ~(UInt128.One << 127)) > (UInt128)0x7fff << 112;
}
