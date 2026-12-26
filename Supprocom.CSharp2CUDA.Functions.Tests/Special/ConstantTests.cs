using Supprocom.CSharp2CUDA.Functions.Special;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.Special;

public class ConstantTests
{
    private const int Precision = 250;

    private static void Check(BigFloat expected, double bound, params double[] parts)
    {
        var sum = SpecialReference.Int(0, Precision);
        foreach (var part in parts)
        {
            sum += BigFloat.Of(part, Precision);
        }

        Assert.True(Math.Abs(((sum - expected) / expected).ToDouble()) <= bound);
    }

    private static void Check(BigFloat expected, DoubleWord value) =>
        Check(expected, Math.ScaleB(1, -105), value.High, value.Low);

    private static void Check(BigFloat expected, TripleWord value) =>
        Check(expected, Math.ScaleB(1, -155), value.High, value.Middle, value.Low);

    [Fact]
    public void EveryConstantMatchesItsDefinition()
    {
        var pi = SpecialReference.Pi(Precision);
        var one = SpecialReference.Int(1, Precision);
        var two = SpecialReference.Int(2, Precision);
        var rootPi = pi.Sqrt();
        Check(pi, Constants.Pi);
        Check(two / pi, Constants.TwoOverPi);
        Check(two / rootPi, Constants.TwoOverSqrtPi);
        Check(rootPi.Scale(-1), Constants.HalfSqrtPi);
        Check(one / rootPi, Constants.InverseSqrtPi);
        Check(one / (two * pi).Sqrt(), Constants.InverseSqrtTwoPi);
        Check(two.Sqrt(), Constants.SqrtTwo);
        Check(one / two.Sqrt(), Constants.InverseSqrtTwo);
        Check(SpecialReference.Ln2(Precision), Constants.Ln2Triple);
        Check(SpecialReference.EulerGamma(Precision), Constants.EulerGammaTriple);
    }
}
