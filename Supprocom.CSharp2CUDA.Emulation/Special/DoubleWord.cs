using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation.Special;

// A number held as the unevaluated sum High + Low of two doubles, High being the sum rounded to a double:
// about 106 bits. Only + - * /, FusedMultiplyAdd and Math.Sqrt, so the same bits on every system.
[StructLayout(LayoutKind.Auto)]
internal readonly record struct DoubleWord(double High, double Low)
{
    public static DoubleWord Of(double x) => new(x, 0);

    // x * y without any rounding, unless the product or its error underflows.
    public static DoubleWord Product(double x, double y)
    {
        var p = x * y;
        return new(p, Math.FusedMultiplyAdd(x, y, -p));
    }

    // x + y without any rounding.
    public static DoubleWord Sum(double x, double y)
    {
        var s = x + y;
        var yPart = s - x;
        var xPart = s - yPart;
        return new(s, (x - xPart) + (y - yPart));
    }

    // high + low renormalized, for |high| >= |low| or high = 0.
    public static DoubleWord Renormalized(double high, double low)
    {
        var s = high + low;
        return new(s, low - (s - high));
    }

    public static DoubleWord operator -(DoubleWord a) => new(-a.High, -a.Low);

    public static DoubleWord operator +(DoubleWord a, DoubleWord b)
    {
        var s = Sum(a.High, b.High);
        var t = Sum(a.Low, b.Low);
        var v = Renormalized(s.High, s.Low + t.High);
        return Renormalized(v.High, v.Low + t.Low);
    }

    public static DoubleWord operator +(DoubleWord a, double b)
    {
        var s = Sum(a.High, b);
        return Renormalized(s.High, s.Low + a.Low);
    }

    public static DoubleWord operator -(DoubleWord a, DoubleWord b) => a + -b;

    public static DoubleWord operator -(DoubleWord a, double b) => a + -b;

    public static DoubleWord operator *(DoubleWord a, DoubleWord b)
    {
        var p = Product(a.High, b.High);
        return Renormalized(p.High, p.Low + ((a.High * b.Low) + (a.Low * b.High)));
    }

    public static DoubleWord operator *(DoubleWord a, double b)
    {
        var p = Product(a.High, b);
        return Renormalized(p.High, p.Low + (a.Low * b));
    }

    public static DoubleWord operator /(DoubleWord a, DoubleWord b)
    {
        var first = a.High / b.High;
        var rest = a - (b * first);
        return Renormalized(first, rest.High / b.High);
    }

    public static DoubleWord operator /(DoubleWord a, double b)
    {
        var first = a.High / b;
        var product = Product(first, b);
        var rest = ((a.High - product.High) - product.Low) + a.Low;
        return Renormalized(first, rest / b);
    }

    // The square root: the double one and one correction step.
    public static DoubleWord Sqrt(DoubleWord a)
    {
        var root = Math.Sqrt(a.High);
        if (root == 0)
        {
            return Of(root);
        }

        var rest = Math.FusedMultiplyAdd(-root, root, a.High) + a.Low;
        return Renormalized(root, rest / (root + root));
    }

    // Both parts times the same power of two.
    public DoubleWord Times(double powerOfTwo) => new(High * powerOfTwo, Low * powerOfTwo);
}
