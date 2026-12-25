namespace Supprocom.CSharp2CUDA.Emulation.Special;

// erf, erfc and erfcx(x) = e^(x^2) erfc(x) in double-double. erfcx satisfies y' = 2 x y - 2/sqrt(pi)
// (from DLMF 7.2.2), which gives its Taylor series around any point from the value there. The values at
// the points j/8 are made at start-up, from the asymptotic series (DLMF 7.12.1) at the far end and back
// towards 0, the direction in which an error dies out.
internal static class ErrorFunction
{
    // UGG override: UGG7001
    // Why: these set the grid of the Taylor series; a finer or longer grid gives the same results.
    private const int
        PointsPerUnit = 8, // grid points per unit of x
        AsymptoticStart = 10, // from here on the asymptotic series is used: its error is below e^-100
        GridSize = (AsymptoticStart * PointsPerUnit) + 1, // points from 0 to AsymptoticStart
        OddStep = 2; // the asymptotic series has the odd factors

    // UGG override: UGG7001
    // Why: a series term below this can't change the result's double.
    private const double
        DoubleTail = 8.881784197001252e-16, // 2^-50: terms from here on are added in double
        NegligibleTerm = 8.470329472543003e-22; // 2^-70

    private static readonly DoubleWord[] Grid = MakeGrid();

    // erfc(x) for a finite x.
    public static Scaled Erfc(DoubleWord x)
    {
        if (x.High < 0)
        {
            var mirrored = Erfc(-x);
            return Scaled.Of(DoubleWord.Of(2) - mirrored.Value.Times(Scaled.PowerOfTwo(mirrored.Exponent)));
        }

        var exponential = Exponential.Exp(-(x * x));
        var scaled = Erfcx(x);
        return new(exponential.Value * scaled.Value, exponential.Exponent + scaled.Exponent);
    }

    // erfcx(x) for a finite x >= 0.
    public static Scaled Erfcx(DoubleWord x)
    {
        if (x.High >= AsymptoticStart)
        {
            var far = ErfcxAsymptotic(x.High);

            // d/dx erfcx(x) is about -erfcx(x) / x here, which is enough for the low part of x.
            return new(far.Value - (far.Value.High * x.Low / x.High), far.Exponent);
        }

        var index = (int)Math.Round(x.High * PointsPerUnit, MidpointRounding.ToEven);
        var center = (double)index / PointsPerUnit;
        return Scaled.Of(Taylor(center, Grid[index], x - center));
    }

    // erfcx(x) for a finite x from the asymptotic range on. For huge x the square of 1 / x vanishes.
    public static Scaled ErfcxAsymptotic(double x)
    {
        var scaled = Scaled.Of(DoubleWord.Of(x)).Normalized();
        var inverse = DoubleWord.Of(1) / x;
        var step = -(inverse * inverse).Times(Scaled.PowerOfTwo(-1));
        var term = DoubleWord.Of(1);
        var sum = term;
        var odd = 1;
        for (; Math.Abs(term.High) > DoubleTail; odd += OddStep)
        {
            term = term * step * odd;
            sum += term;
        }

        var tail = 0.0;
        for (var small = term.High; Math.Abs(small) > NegligibleTerm; odd += OddStep)
        {
            small *= step.High * odd;
            tail += small;
        }

        sum += tail;
        return new(Constants.InverseSqrtPi * sum / scaled.Value, -scaled.Exponent);
    }

    // erfcx(x) for x >= 0 in double alone: enough for the steps of an iteration.
    public static double ErfcxDouble(double x)
    {
        if (x >= AsymptoticStart)
        {
            var step = -1 / (2 * x * x);
            var term = 1.0;
            var sum = term;
            for (var odd = 1; ; odd += OddStep)
            {
                term *= step * odd;
                var next = sum + term;
                if (next == sum)
                {
                    return Constants.InverseSqrtPi.High * sum / x;
                }

                sum = next;
            }
        }

        var index = (int)Math.Round(x * PointsPerUnit, MidpointRounding.ToEven);
        var center = (double)index / PointsPerUnit;
        var h = x - center;
        var previous = Grid[index].High;
        var current = ((2 * center * previous) - Constants.TwoOverSqrtPi.High) * h;
        var total = previous + current;
        for (var n = 2; ; n++)
        {
            var following = 2 * h * ((center * current) + (h * previous)) / n;
            var added = total + following;
            if (added == total && total + current == total)
            {
                return total;
            }

            total = added;
            previous = current;
            current = following;
        }
    }

    // erf(x) by its Maclaurin series (DLMF 7.6.1), for |x| <= 1.
    public static DoubleWord ErfSeries(DoubleWord x)
    {
        var negatedSquare = -(x * x);
        var power = x;
        var sum = x;
        var limit = Math.Abs(x.High) * NegligibleTerm;
        for (var n = 1; Math.Abs(power.High) > limit; n++)
        {
            power = power * negatedSquare / n;
            sum += power / ((2 * n) + 1);
        }

        return Constants.TwoOverSqrtPi * sum;
    }

    // The value at center + h of the solution of y' = 2 x y - 2/sqrt(pi) that has the value y at center.
    // The terms t_n of the series obey t_(n+1) = 2 h (center t_n + h t_(n-1)) / (n + 1).
    private static DoubleWord Taylor(double center, DoubleWord y, DoubleWord h)
    {
        var previous = y;
        var current = ((y * (2 * center)) - Constants.TwoOverSqrtPi) * h;
        var sum = previous + current;
        var n = 2;
        for (; Math.Abs(previous.High) + Math.Abs(current.High) > DoubleTail * sum.High; n++)
        {
            var following = ((current * center) + (h * previous)) * h * 2 / n;
            sum += following;
            previous = current;
            current = following;
        }

        var (before, last, tail) = (previous.High, current.High, 0.0);
        for (; Math.Abs(before) + Math.Abs(last) > NegligibleTerm * sum.High; n++)
        {
            var following = 2 * h.High * ((center * last) + (h.High * before)) / n;
            tail += following;
            before = last;
            last = following;
        }

        return sum + tail;
    }

    private static DoubleWord[] MakeGrid()
    {
        var grid = new DoubleWord[GridSize];
        var far = ErfcxAsymptotic(AsymptoticStart);
        grid[^1] = far.Value.Times(Scaled.PowerOfTwo(far.Exponent));
        var back = DoubleWord.Of(-1.0 / PointsPerUnit);
        for (var i = grid.Length - 1; i > 0; i--)
        {
            grid[i - 1] = Taylor((double)i / PointsPerUnit, grid[i], back);
        }

        return grid;
    }
}
