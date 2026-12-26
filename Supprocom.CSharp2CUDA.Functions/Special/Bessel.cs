namespace Supprocom.CSharp2CUDA.Functions.Special;

// J_0, J_1, Y_0 and Y_1 for x > 0 before their rounding: the power series (DLMF 10.2.2 and 10.8.1) in
// double-double while its cancellation, about e^x, leaves enough bits, then Hankel's asymptotic series
// (DLMF 10.17.3 and 10.17.4).
internal static class Bessel
{
    // UGG override: UGG7001
    // Why: at 25 the power series keeps over 70 bits and the asymptotic series' error is below 2^-70;
    // moving this only trades one error for the other.
    private const double
        AsymptoticStart = 25;

    // UGG override: UGG7001
    // Why: a series term below these can't change the result's double.
    private const double
        TripleTerm = 0.00390625, // 2^-8: larger terms need three doubles
        DoubleTerm = 2.1684043449710089e-19, // 2^-62: smaller terms need one double
        NegligiblePowerTerm = 3.009265538105056e-36, // 2^-118, as the sum passes through zeros
        NegligibleAsymptoticTerm = 8.470329472543003e-22; // 2^-70

    // UGG override: UGG7001
    // Why: these are the places of the eighth and the quarter turn, and the sign of the series' terms.
    private const int
        EighthShift = 125, // an eighth turn is 2^125
        QuarterShift = 126, // a quarter turn is 2^126
        SignBit = 2; // the bit of m that gives the sign of the m-th term

    // J_order(x) for order 0 or 1 and a finite x > 0.
    public static Scaled First(int order, double x) => x < AsymptoticStart
        ? FirstSeries(order, x)
        : Asymptotic(order, x, second: false);

    // Y_order(x) for order 0 or 1 and a finite x > 0.
    public static Scaled Second(int order, double x) => x < AsymptoticStart
        ? SecondSeries(order, x)
        : Asymptotic(order, x, second: true);

    private static Scaled FirstSeries(int order, double x)
    {
        var negatedSquare = -DoubleWord.Product(x, x).Times(Scaled.PowerOfTwo(-2));

        // term = (-x^2/4)^k / (k! (k + order)!). The sum passes through zeros, and the error of a term is
        // in proportion to its size: large terms in three doubles, smaller ones in two, the rest in one.
        var term = TripleWord.Of(1);
        var sum = term;
        var k = 1;
        for (; Math.Abs(term.High) > TripleTerm || k < x; k++)
        {
            term = (term * negatedSquare).DividedBy((double)k * (k + order));
            sum += term;
        }

        var middle = term.ToDoubleWord();
        for (; Math.Abs(middle.High) > DoubleTerm; k++)
        {
            middle = middle * negatedSquare / ((double)k * (k + order));
            sum += TripleWord.Of(middle);
        }

        var tail = 0.0;
        for (var small = middle.High; Math.Abs(small) > NegligiblePowerTerm; k++)
        {
            small *= negatedSquare.High / ((double)k * (k + order));
            tail += small;
        }

        var value = (sum + TripleWord.Of(tail)).ToDoubleWord();

        // (x/2)^order times the sum; x itself keeps its exponent apart, as it may be denormal.
        return order == 0
            ? Scaled.Of(value)
            : Scaled.Of(DoubleWord.Of(x)).Normalized().Times(value * Scaled.PowerOfTwo(-1));
    }

    private static Scaled SecondSeries(int order, double x)
    {
        var negatedSquare = -DoubleWord.Product(x, x).Times(Scaled.PowerOfTwo(-2));

        // As in FirstSeries, with harmonic = 1 + 1/2 + ... + 1/k and the sum of weight_k term_k, where
        // weight_k is H_k for Y_0 and H_k + H_(k+1) for Y_1.
        var term = TripleWord.Of(1);
        var sum = term;
        var harmonic = TripleWord.Of(0);
        var weighted = TripleWord.Of(order);
        var k = 1;
        for (; Math.Abs(term.High) > TripleTerm || k < x; k++)
        {
            term = (term * negatedSquare).DividedBy((double)k * (k + order));
            sum += term;
            harmonic += TripleWord.Of(1).DividedBy(k);
            var weight = order == 0
                ? harmonic
                : harmonic + harmonic + TripleWord.Of(1).DividedBy(k + 1);
            weighted += (term * new DoubleWord(weight.High, weight.Middle)) + (term * DoubleWord.Of(weight.Low));
        }

        var middle = term.ToDoubleWord();
        var harmonicMiddle = harmonic.ToDoubleWord();
        for (; Math.Abs(middle.High) > DoubleTerm; k++)
        {
            middle = middle * negatedSquare / ((double)k * (k + order));
            sum += TripleWord.Of(middle);
            harmonicMiddle += DoubleWord.Of(1) / k;
            var weight = order == 0
                ? harmonicMiddle
                : harmonicMiddle + harmonicMiddle + (DoubleWord.Of(1) / (k + 1));
            weighted += TripleWord.Of(middle * weight);
        }

        var (tail, weightedTail, harmonicTail) = (0.0, 0.0, harmonicMiddle.High);
        for (var small = middle.High; Math.Abs(small) > NegligiblePowerTerm; k++)
        {
            small *= negatedSquare.High / ((double)k * (k + order));
            tail += small;
            harmonicTail += 1.0 / k;
            var weight = order == 0 ? harmonicTail : harmonicTail + harmonicTail + (1.0 / (k + 1));
            weightedTail += small * weight;
        }

        sum += TripleWord.Of(tail);
        weighted += TripleWord.Of(weightedTail);

        return SecondFromSums(order, x, sum, weighted);
    }

    // Y_order from S = sum of term_k and W = sum of weight_k term_k (DLMF 10.8.1).
    private static Scaled SecondFromSums(int order, double x, TripleWord sum, TripleWord weighted)
    {
        // ln(x/2) + gamma.
        var logarithm = Exponential.LogTriple(x) - Constants.Ln2Triple + Constants.EulerGammaTriple;
        var product = (sum * new DoubleWord(logarithm.High, logarithm.Middle))
            + (sum * DoubleWord.Of(logarithm.Low));
        if (order == 0)
        {
            // Y_0 = (2/pi) ((ln(x/2) + gamma) J_0 - sum of H_k term_k).
            return Scaled.Of(Constants.TwoOverPi * (product - weighted).ToDoubleWord());
        }

        // Y_1 = (2/pi) (-1/x + (ln(x/2) + gamma) (x/2) S - (x/4) W), with J_1 = (x/2) S. The power of two
        // of x is kept apart, as 1/x may be too large for a double.
        var scaled = Scaled.Of(DoubleWord.Of(x)).Normalized();
        var mantissa = scaled.Value.High;
        var rest = (product - (weighted * DoubleWord.Of(0.5))) * DoubleWord.Of(mantissa / 2);
        var power = Scaled.PowerOfTwo(2 * scaled.Exponent);
        var shifted = new TripleWord(rest.High * power, rest.Middle * power, rest.Low * power);
        var bracket = shifted - (TripleWord.Of(1) / DoubleWord.Of(mantissa));
        return new(Constants.TwoOverPi * bracket.ToDoubleWord(), -scaled.Exponent);
    }

    private static Scaled Asymptotic(int order, double x, bool second)
    {
        // P takes the even terms a_m(order) / x^m, Q the odd ones, with alternating signs.
        var mu = 4.0 * order * order;
        var term = DoubleWord.Of(1);
        var p = term;
        var q = DoubleWord.Of(0);
        var previous = double.PositiveInfinity;
        for (var m = 1; Math.Abs(term.High) > NegligibleAsymptoticTerm && Math.Abs(term.High) < previous; m++)
        {
            previous = Math.Abs(term.High);
            var odd = (2.0 * m) - 1;
            term = term * (mu - (odd * odd)) / (8.0 * m) / x;
            // The terms go +Q, -P, -Q, +P, ... from m = 1 on.
            var signed = (m & SignBit) == 0 ? term : -term;
            if (int.IsEvenInteger(m))
            {
                p += signed;
            }
            else
            {
                q += signed;
            }
        }

        // The phase x - order pi/2 - pi/4, taken off in turns, where it is exact.
        var turn = CoreMath.Double.CoreMathTrig.Turns(x)
            - (UInt128.One << EighthShift) - ((UInt128)(uint)order << QuarterShift);
        Circle.SinCos(turn, out var sine, out var cosine);
        var combined = second ? (sine * p) + (cosine * q) : (cosine * p) - (sine * q);

        // sqrt(2 / (pi x)), with an even power of two taken out of x first.
        var scaled = Scaled.Of(DoubleWord.Of(x)).Normalized();
        var half = scaled.Exponent / 2;
        var reduced = scaled.Value.High * Scaled.PowerOfTwo(scaled.Exponent - (2 * half));
        var amplitude = DoubleWord.Sqrt(Constants.TwoOverPi / reduced);
        return new(amplitude * combined, -half);
    }
}
