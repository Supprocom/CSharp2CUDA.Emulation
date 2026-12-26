using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.Special;

// A number held as the unevaluated sum of three doubles of falling size: about 150 bits. For the few
// places where a cancellation eats more than a DoubleWord has to spare.
[StructLayout(LayoutKind.Auto)]
internal readonly record struct TripleWord(double High, double Middle, double Low)
{
    public static TripleWord Of(double x) => new(x, 0, 0);

    public static TripleWord Of(DoubleWord x) => new(x.High, x.Low, 0);

    public DoubleWord ToDoubleWord() => DoubleWord.Renormalized(High, Middle + Low);

    public static TripleWord operator -(TripleWord a) => new(-a.High, -a.Middle, -a.Low);

    public static TripleWord operator +(TripleWord a, TripleWord b)
    {
        var first = DoubleWord.Sum(a.High, b.High);
        var second = DoubleWord.Sum(a.Middle, b.Middle);
        var middle = DoubleWord.Sum(second.High, first.Low);
        return Renormalized(first.High, middle.High, a.Low + b.Low + second.Low + middle.Low);
    }

    public static TripleWord operator -(TripleWord a, TripleWord b) => a + -b;

    public static TripleWord operator *(TripleWord a, DoubleWord b)
    {
        var top = DoubleWord.Product(a.High, b.High);
        var left = DoubleWord.Product(a.High, b.Low);
        var right = DoubleWord.Product(a.Middle, b.High);
        var cross = DoubleWord.Sum(left.High, right.High);
        var middle = DoubleWord.Sum(cross.High, top.Low);
        var low = cross.Low + middle.Low + left.Low + right.Low + (a.Middle * b.Low) + (a.Low * b.High);
        return Renormalized(top.High, middle.High, low);
    }

    // Long division: three quotient digits.
    public static TripleWord operator /(TripleWord a, DoubleWord b)
    {
        var first = a.High / b.High;
        var rest = a - (Of(first) * b);
        var second = rest.High / b.High;
        rest -= Of(second) * b;
        return Renormalized(first, second, rest.High / b.High);
    }

    // Long division by a double: what a quotient digit leaves is exact but for the lowest part.
    public TripleWord DividedBy(double divisor)
    {
        var first = High / divisor;
        var product = DoubleWord.Product(first, divisor);
        var rest = DoubleWord.Sum(High - product.High, -product.Low);
        var next = DoubleWord.Sum(rest.High, Middle);
        var second = next.High / divisor;
        var secondProduct = DoubleWord.Product(second, divisor);
        var third = (next.High - secondProduct.High - secondProduct.Low + next.Low + rest.Low + Low) / divisor;
        return Renormalized(first, second, third);
    }

    private static TripleWord Renormalized(double high, double middle, double low)
    {
        var bottom = DoubleWord.Sum(middle, low);
        var top = DoubleWord.Sum(high, bottom.High);
        var rest = DoubleWord.Sum(top.Low, bottom.Low);
        return new(top.High, rest.High, rest.Low);
    }
}
