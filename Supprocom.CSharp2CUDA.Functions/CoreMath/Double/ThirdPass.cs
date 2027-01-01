namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// The last pass of the double functions: binary128 rounded to odd at 113 bits narrows to the correctly rounded double.
internal static class ThirdPass
{
    internal static double Exp(double x) => Narrow(Float128Transcendental.Exp(Widen(x), toOdd: true));

    internal static double Exp2(double x) => Narrow(Float128Transcendental.Exp2(Widen(x), toOdd: true));

    internal static double Exp10(double x) => Narrow(Float128Transcendental.Exp10(Widen(x), toOdd: true));

    internal static double Expm1(double x) => Narrow(Float128Transcendental.Expm1(Widen(x), toOdd: true));

    internal static double Log(double x) => Narrow(Float128Transcendental.Log(Widen(x), toOdd: true));

    internal static double Log2(double x) => Narrow(Float128Transcendental.Log2(Widen(x), toOdd: true));

    internal static double Log10(double x) => Narrow(Float128Transcendental.Log10(Widen(x), toOdd: true));

    internal static double Log1p(double x) => Narrow(Float128Transcendental.Log1p(Widen(x), toOdd: true));

    internal static double Sin(double x) => Narrow(Float128Transcendental.Sin(Widen(x), toOdd: true));

    internal static double Cos(double x) => Narrow(Float128Transcendental.Cos(Widen(x), toOdd: true));

    internal static double Tan(double x) => Narrow(Float128Transcendental.Tan(Widen(x), toOdd: true));

    internal static double Asin(double x) => Narrow(Float128Transcendental.Asin(Widen(x), toOdd: true));

    internal static double Acos(double x) => Narrow(Float128Transcendental.Acos(Widen(x), toOdd: true));

    internal static double Atan(double x) => Narrow(Float128Transcendental.Atan(Widen(x), toOdd: true));

    internal static double Sinh(double x) => Narrow(Float128Transcendental.Sinh(Widen(x), toOdd: true));

    internal static double Cosh(double x) => Narrow(Float128Transcendental.Cosh(Widen(x), toOdd: true));

    internal static double Tanh(double x) => Narrow(Float128Transcendental.Tanh(Widen(x), toOdd: true));

    internal static double Asinh(double x) => Narrow(Float128Transcendental.Asinh(Widen(x), toOdd: true));

    internal static double Acosh(double x) => Narrow(Float128Transcendental.Acosh(Widen(x), toOdd: true));

    internal static double Atanh(double x) => Narrow(Float128Transcendental.Atanh(Widen(x), toOdd: true));

    internal static double SinPi(double x) => Narrow(Float128Transcendental.SinPi(Widen(x), toOdd: true));

    internal static double CosPi(double x) => Narrow(Float128Transcendental.CosPi(Widen(x), toOdd: true));

    internal static double Pow(double x, double y) => Narrow(Float128Transcendental.Pow(Widen(x), Widen(y), toOdd: true));

    // Both arguments are finite and nonzero.
    internal static double Atan2(double y, double x) => Narrow(Float128Transcendental.Atan2(Widen(y), Widen(x), toOdd: true));

    private static UInt128 Widen(double value) => Float128Operations.FromDouble(value);

    private static double Narrow(UInt128 bits) => Float128Operations.ToDouble(bits);
}
