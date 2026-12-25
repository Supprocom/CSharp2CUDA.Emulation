namespace Supprocom.CSharp2CUDA.Emulation.Special;

// The modified Bessel functions of the first kind I_0 and I_1: the power series (DLMF 10.25.2), whose
// terms are all positive, and for large x the asymptotic series (DLMF 10.40.1).
internal static class ModifiedBessel
{
    // UGG override: UGG7001
    // Why: the asymptotic series leaves out a part of e^(-2x) times the result, below 2^-72 from 25 on.
    private const double
        AsymptoticStart = 25;

    // UGG override: UGG7001
    // Why: a series term this far below the sum can't change the result's double.
    private const double
        DoubleTail = 1.1102230246251565e-16, // 2^-53: terms from here on are added in double
        NegligibleTerm = 8.470329472543003e-22; // 2^-70

    public static double Evaluate(int order, double x)
    {
        if (double.IsNaN(x))
        {
            return x;
        }

        var magnitude = Math.Abs(x);
        var result = magnitude;
        if (magnitude < AsymptoticStart)
        {
            result = Series(order, magnitude);
        }
        else if (double.IsFinite(magnitude))
        {
            result = Asymptotic(order, magnitude);
        }

        // I_1 is odd, I_0 is even.
        return order == 0 ? result : Math.CopySign(result, x);
    }

    private static double Series(int order, double x)
    {
        var square = DoubleWord.Product(x, x).Times(Scaled.PowerOfTwo(-2));
        var term = DoubleWord.Of(1);
        var sum = term;
        var k = 1;
        while (term.High > DoubleTail * sum.High)
        {
            term = term * square / ((double)k * (k + order));
            sum += term;
            k++;
        }

        var tail = 0.0;
        for (var small = term.High; small > NegligibleTerm * sum.High; k++)
        {
            small *= square.High / ((double)k * (k + order));
            tail += small;
        }

        sum += tail;
        return order == 0
            ? sum.High
            : Scaled.Of(DoubleWord.Of(x)).Normalized().Times(sum * Scaled.PowerOfTwo(-1)).ToDouble();
    }

    private static double Asymptotic(int order, double x)
    {
        var mu = 4.0 * order * order;
        var term = DoubleWord.Of(1);
        var sum = term;
        for (var k = 1; Math.Abs(term.High) > NegligibleTerm; k++)
        {
            var odd = (2.0 * k) - 1;
            term = term * ((odd * odd) - mu) / (8.0 * k) / x;
            sum += term;
        }

        var exponential = Exponential.Exp(DoubleWord.Of(x));
        var value = exponential.Value * sum * Constants.InverseSqrtTwoPi / DoubleWord.Sqrt(DoubleWord.Of(x));
        return new Scaled(value, exponential.Exponent).ToDouble();
    }
}
