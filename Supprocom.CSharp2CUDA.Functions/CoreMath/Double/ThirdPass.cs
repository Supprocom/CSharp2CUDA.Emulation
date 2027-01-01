namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

// The last pass of the double functions: binary128 rounded to odd at 113 bits (the functions' second argument, toOdd)
// narrows to the correctly rounded double. atan2's arguments have to be finite and nonzero.
internal static class ThirdPass
{
    internal static double Of(Func<UInt128, bool, UInt128> function, double x) => Narrow(function(Widen(x), true));

    // For pow and atan2.
    internal static double Of(Func<UInt128, UInt128, bool, UInt128> function, double x, double y) =>
        Narrow(function(Widen(x), Widen(y), true));

    private static UInt128 Widen(double value) => Float128Operations.FromDouble(value);

    private static double Narrow(UInt128 bits) => Float128Operations.ToDouble(bits);
}
