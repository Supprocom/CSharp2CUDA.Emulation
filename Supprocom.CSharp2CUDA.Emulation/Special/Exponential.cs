namespace Supprocom.CSharp2CUDA.Emulation.Special;

// exp and log in double-double, from their series (DLMF 4.2.19 and 4.6.4).
internal static class Exponential
{
    // UGG override: UGG7001
    // Why: these set the argument reductions; other values give the same results at another cost or accuracy.
    private const int
        Steps = 64, // table entries 2^(j/64)
        RootCount = 6, // square roots that take 2 to 2^(1/64), as 2^6 = 64
        ArgumentLimit = 1500, // beyond +-1500, e^x is infinite or zero in every use here
        OddStep = 2; // the artanh series has the odd powers

    // UGG override: UGG7001
    // Why: a series term below this can't change the result's double.
    private const double
        DoubleTail = 8.881784197001252e-16, // 2^-50: terms from here on are added in double
        NegligibleTerm = 7.888609052210118e-31; // 2^-100

    // UGG override: UGG7001
    // Why: these are ln 2 / 64 in three parts and 64 / ln 2, mathematical constants.
    private const double
        StepHigh = 0.010830424696249145,
        StepMiddle = 3.623510646634843e-19,
        StepLow = 8.918294435025331e-36,
        StepsPerUnit = 92.33262065996786;

    // UGG override: UGG7001
    // Why: these are ln 2 in three parts, a mathematical constant.
    private const double
        Ln2High = 0.6931471805599453,
        Ln2Middle = 2.3190468138462996e-17,
        Ln2Low = 5.707708438416212e-34;

    private static readonly DoubleWord[] Powers = MakePowers();

    // e^a.
    public static Scaled Exp(DoubleWord a)
    {
        if (double.IsNaN(a.High))
        {
            return Scaled.Of(a);
        }

        if (Math.Abs(a.High) > ArgumentLimit)
        {
            // Far outside the range of a double: an exponent that rounds to infinity or to zero.
            return new(DoubleWord.Of(1), a.High > 0 ? 2 * ArgumentLimit : -2 * ArgumentLimit);
        }

        var k = Math.Round(a.High * StepsPerUnit, MidpointRounding.ToEven);
        var r = a - DoubleWord.Product(k, StepHigh) - DoubleWord.Product(k, StepMiddle) - (k * StepLow);
        var sum = DoubleWord.Of(1) + r;
        var term = r;
        var n = 2;
        for (; Math.Abs(term.High) > DoubleTail; n++)
        {
            term = term * r / n;
            sum += term;
        }

        var tail = 0.0;
        for (var small = term.High; Math.Abs(small) > NegligibleTerm; n++)
        {
            small *= r.High / n;
            tail += small;
        }

        sum += tail;

        var index = (int)k;
        var exponent = (int)Math.Floor((double)index / Steps);
        return new(sum * Powers[index - (exponent * Steps)], exponent);
    }

    // ln x for a positive finite x.
    public static DoubleWord Log(DoubleWord x)
    {
        var scaled = Scaled.Of(x).Normalized();
        var m = scaled.Value;
        var exponent = scaled.Exponent;
        if (m.High > Constants.SqrtTwo.High)
        {
            m = m.Times(Scaled.PowerOfTwo(-1));
            exponent++;
        }

        // ln m = 2 artanh z with z = (m - 1) / (m + 1).
        var z = (m - 1) / (m + 1);
        var square = z * z;
        var power = z;
        var sum = z;
        var n = 3;
        for (; Math.Abs(power.High) > DoubleTail; n += OddStep)
        {
            power *= square;
            sum += power / n;
        }

        var tail = 0.0;
        for (var small = power.High; Math.Abs(small) > NegligibleTerm; n += OddStep)
        {
            small *= square.High;
            tail += small / n;
        }

        sum += tail;
        return (sum + sum)
            + DoubleWord.Product(exponent, Ln2High)
            + DoubleWord.Product(exponent, Ln2Middle)
            + (exponent * Ln2Low);
    }

    // ln x in three doubles for a positive finite x.
    public static TripleWord LogTriple(double x)
    {
        var scaled = Scaled.Of(DoubleWord.Of(x)).Normalized();
        var m = scaled.Value.High;
        var exponent = scaled.Exponent;
        if (m > Constants.SqrtTwo.High)
        {
            m /= 2;
            exponent++;
        }

        // ln m = 2 artanh z with z = (m - 1) / (m + 1), |z| < 0.18: only z itself needs all three doubles.
        var z = TripleWord.Of(m - 1) / DoubleWord.Sum(m, 1);
        var first = z.ToDoubleWord();
        var square = first * first;
        var power = first;
        var rest = DoubleWord.Of(0);
        for (var n = 3; Math.Abs(power.High) > NegligibleTerm; n += OddStep)
        {
            power *= square;
            rest += power / n;
        }

        var half = z + TripleWord.Of(rest);
        return half + half + (Constants.Ln2Triple * DoubleWord.Of(exponent));
    }

    // ln x in double alone, for a normal x: enough for the steps of an iteration.
    public static double LogDouble(double x)
    {
        var exponent = Math.ILogB(x);
        var m = x * Scaled.PowerOfTwo(-exponent);
        if (m > Constants.SqrtTwo.High)
        {
            m /= 2;
            exponent++;
        }

        var z = (m - 1) / (m + 1);
        var square = z * z;
        var power = z;
        var sum = z;
        for (var n = 3; ; n += OddStep)
        {
            power *= square;
            var next = sum + (power / n);
            if (next == sum)
            {
                return (2 * sum) + (exponent * Ln2High);
            }

            sum = next;
        }
    }

    private static DoubleWord[] MakePowers()
    {
        var step = DoubleWord.Of(2);
        for (var i = 0; i < RootCount; i++)
        {
            step = DoubleWord.Sqrt(step);
        }

        var powers = new DoubleWord[Steps];
        powers[0] = DoubleWord.Of(1);
        for (var i = 1; i < powers.Length; i++)
        {
            powers[i] = powers[i - 1] * step;
        }

        return powers;
    }
}
