namespace Supprocom.CSharp2CUDA.Emulation.Special;

// The inverses of erf and erfc. Each runs Newton's method in double until the steps stop going the one way
// that the shape of the function allows, then takes one more step with the residual in double-double.
internal static class InverseErrorFunction
{
    // UGG override: UGG7001
    // Why: below this input, the second term of the series of the inverse of erf is under 2^-80 of the first.
    private const double
        LinearInput = 9.094947017729282e-13; // 2^-40

    // y with erf(y) = x, for |x| <= 0.5.
    public static Scaled InverseErf(double x)
    {
        var magnitude = Math.Abs(x);
        if (magnitude <= LinearInput)
        {
            return Scaled.Of(DoubleWord.Of(x)).Normalized().Times(Constants.HalfSqrtPi);
        }

        // erf is concave for y >= 0: from below the root, Newton's steps rise towards it and never pass it.
        var y = magnitude * Constants.HalfSqrtPi.High;
        while (true)
        {
            var next = y + ((magnitude - ErfDouble(y)) * Constants.HalfSqrtPi.High * ExpDouble(y * y));
            if (next <= y)
            {
                break;
            }

            y = next;
        }

        var residual = -(ErrorFunction.ErfSeries(DoubleWord.Of(y)) - magnitude);
        var step = residual.High * Constants.HalfSqrtPi.High * ExpDouble(y * y);
        var root = DoubleWord.Renormalized(y, step);
        return Scaled.Of(x < 0 ? -root : root);
    }

    // y with erfc(y) = t, for 0 < t <= 0.5.
    public static DoubleWord InverseErfc(double t)
    {
        var minusLog = -Exponential.Log(DoubleWord.Of(t));

        // ln erfc is concave and erfc(y) <= e^(-y^2): from sqrt(-ln t), which is above the root,
        // Newton's steps fall towards it and never pass it.
        var y = Math.Sqrt(minusLog.High);
        while (true)
        {
            var scaled = ErrorFunction.ErfcxDouble(y);
            var difference = minusLog.High - (y * y) + Exponential.LogDouble(scaled);
            var next = y + (difference * Constants.HalfSqrtPi.High * scaled);
            if (next >= y)
            {
                break;
            }

            y = next;
        }

        // erfc(y) - t = e^(-y^2) (erfcx(y) - e^(y^2 + ln t)).
        var exponential = Exponential.Exp(DoubleWord.Product(y, y) - minusLog);
        var scaledRoot = ErrorFunction.Erfcx(DoubleWord.Of(y));
        var residual = scaledRoot.Value.Times(Scaled.PowerOfTwo(scaledRoot.Exponent))
            - exponential.Value.Times(Scaled.PowerOfTwo(exponential.Exponent));
        return DoubleWord.Renormalized(y, residual.High * Constants.HalfSqrtPi.High);
    }

    private static double ErfDouble(double x)
    {
        var negatedSquare = -(x * x);
        var power = x;
        var sum = x;
        for (var n = 1; ; n++)
        {
            power = power * negatedSquare / n;
            var next = sum + (power / ((2 * n) + 1));
            if (next == sum)
            {
                return Constants.TwoOverSqrtPi.High * sum;
            }

            sum = next;
        }
    }

    private static double ExpDouble(double x)
    {
        var term = 1.0;
        var sum = term;
        for (var n = 1; ; n++)
        {
            term = term * x / n;
            var next = sum + term;
            if (next == sum)
            {
                return sum;
            }

            sum = next;
        }
    }
}
