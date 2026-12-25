namespace Supprocom.CSharp2CUDA.Emulation.Special;

// J_n and Y_n through C_(n+1) = (2n/x) C_n - C_(n-1) (DLMF 10.6.1) in double-double: upwards where that
// is stable (Y_n always, J_n for n <= x), downwards from far above for J_n with n > x (Miller's method).
// The time grows in proportion to n.
internal static class BesselRecurrence
{
    // UGG override: UGG7001
    // Why: below this x, the second term of the series of J_n and Y_n is under 2^-80 of the first.
    private const double
        LeadingTermInput = 9.094947017729282e-13; // 2^-40

    // UGG override: UGG7001
    // Why: Miller's method starts where the growing solution has passed 2^80, so that the orders left out
    // of the sum that gives the scale are below 2^-70 of J_n; values over 2^500 are scaled down before they
    // can overflow.
    private const double
        StartGrowth = 1.2089258196146292e24, // 2^80
        Large = 3.273390607896142e150; // 2^500

    // UGG override: UGG7001
    // Why: these are the scaling step, and an exponent that no double reaches, above or below.
    private const int
        ScaleStep = 500, // the exponent of one scaling
        OutOfRange = 1100; // 2^1100 overflows and 2^-1100 rounds to zero

    // UGG override: UGG7001
    // Why: the recurrence starts from the orders 0 and 1.
    private const int
        HighestStartOrder = 1;

    public static double First(int n, double x)
    {
        if (double.IsNaN(x) || n < 0)
        {
            return double.NaN;
        }

        var magnitude = Math.Abs(x);

        // J_n(-x) = (-1)^n J_n(x).
        var sign = x < 0 && int.IsOddInteger(n) ? -1.0 : 1.0;
        if (double.IsPositiveInfinity(magnitude))
        {
            return sign * 0.0;
        }

        if (n <= HighestStartOrder)
        {
            if (magnitude == 0)
            {
                return n == 0 ? 1 : x;
            }

            return sign * Bessel.First(n, magnitude).ToDouble();
        }

        // |J_n(x)| <= (x/2)^n / n! <= (e x / (2n))^n (DLMF 10.14.4): zero in a double for these.
        if (magnitude == 0 || (n >= OutOfRange && Math.E * magnitude <= n))
        {
            return sign * 0.0;
        }

        if (magnitude < LeadingTermInput)
        {
            return sign * LeadingFirst(n, magnitude).ToDouble();
        }

        return sign * (n <= magnitude ? Upwards(n, magnitude, second: false) : Miller(n, magnitude)).ToDouble();
    }

    public static double Second(int n, double x)
    {
        if (double.IsNaN(x) || n < 0 || x < 0)
        {
            return double.NaN;
        }

        if (x == 0)
        {
            return double.NegativeInfinity;
        }

        if (double.IsPositiveInfinity(x))
        {
            return 0;
        }

        if (n <= HighestStartOrder)
        {
            return Bessel.Second(n, x).ToDouble();
        }

        return (x < LeadingTermInput ? LeadingSecond(n, x) : Upwards(n, x, second: true)).ToDouble();
    }

    // (x/2)^n / n!
    private static Scaled LeadingFirst(int n, double x)
    {
        var scaled = Scaled.Of(DoubleWord.Of(x)).Normalized();
        var product = Scaled.Of(DoubleWord.Of(1));
        for (var k = 1; k <= n && product.Exponent > -OutOfRange; k++)
        {
            var factor = new Scaled(scaled.Value / k, product.Exponent + scaled.Exponent - 1);
            product = factor.Times(product.Value);
        }

        return product;
    }

    // -(n-1)! (2/x)^n / pi
    private static Scaled LeadingSecond(int n, double x)
    {
        var scaled = Scaled.Of(DoubleWord.Of(x)).Normalized();
        var inverse = DoubleWord.Of(1) / scaled.Value;
        var product = new Scaled(-(Constants.TwoOverPi * inverse), -scaled.Exponent);
        for (var k = 1; k < n && product.Exponent < OutOfRange; k++)
        {
            var factor = new Scaled(inverse * (2.0 * k), product.Exponent - scaled.Exponent);
            product = factor.Times(product.Value);
        }

        return product;
    }

    // From the orders 0 and 1 up to n >= 2.
    private static Scaled Upwards(int n, double x, bool second)
    {
        var zero = second ? Bessel.Second(0, x) : Bessel.First(0, x);
        var one = second ? Bessel.Second(1, x) : Bessel.First(1, x);
        var previous = zero.Value.Times(Scaled.PowerOfTwo(zero.Exponent));
        var current = one.Value.Times(Scaled.PowerOfTwo(one.Exponent));
        var factor = DoubleWord.Of(2) / x;
        var exponent = 0;
        for (var k = 1; k < n; k++)
        {
            var next = (factor * k * current) - previous;
            previous = current;
            current = next;
            if (Math.Abs(current.High) > Large)
            {
                previous = previous.Times(Scaled.PowerOfTwo(-ScaleStep));
                current = current.Times(Scaled.PowerOfTwo(-ScaleStep));
                exponent += ScaleStep;

                // Beyond x the values only grow, so this is an overflow.
                if (exponent > OutOfRange && k > x)
                {
                    break;
                }
            }
        }

        return new(current, exponent);
    }

    private static Scaled Miller(int n, double x)
    {
        var factor = DoubleWord.Of(2) / x;

        // Upwards from n in double, the other solution grows as fast as J falls: go on until it has
        // grown enough, and start there.
        var below = 0.0;
        var growing = 1.0;
        var start = (long)n + 1;
        while (Math.Abs(growing) <= StartGrowth)
        {
            var next = (factor.High * start * growing) - below;
            below = growing;
            growing = next;
            start++;
        }

        // Downwards from there; J_0 + 2 (J_2 + J_4 + ...) = 1 (DLMF 10.12.4) gives the scale.
        var above = DoubleWord.Of(0);
        var current = DoubleWord.Of(1);
        var sum = DoubleWord.Of(0);
        var found = DoubleWord.Of(0);
        long exponent = 0;
        long foundExponent = 0;
        for (var k = start; k > 0; k--)
        {
            if (long.IsEvenInteger(k))
            {
                sum += current + current;
            }

            var next = (factor * k * current) - above;
            above = current;
            current = next;
            if (k - 1 == n)
            {
                found = current;
                foundExponent = exponent;
            }

            if (Math.Abs(current.High) > Large)
            {
                above = above.Times(Scaled.PowerOfTwo(-ScaleStep));
                current = current.Times(Scaled.PowerOfTwo(-ScaleStep));
                sum = sum.Times(Scaled.PowerOfTwo(-ScaleStep));
                exponent += ScaleStep;
            }
        }

        sum += current;
        // The difference is at most 0, and at least minus the number of steps, far inside an int.
        return new(found / sum, (int)(foundExponent - exponent));
    }
}
