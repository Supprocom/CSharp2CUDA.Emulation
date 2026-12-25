namespace Supprocom.CSharp2CUDA.Emulation.Special;

// Mathematical constants to double-double precision. The tests compute each again from its definition.
internal static class Constants
{
    public static readonly DoubleWord Pi = new(3.141592653589793, 1.2246467991473532e-16);
    public static readonly DoubleWord TwoOverPi = new(0.6366197723675814, -3.935735335036497e-17);
    public static readonly DoubleWord TwoOverSqrtPi = new(1.1283791670955126, 1.533545961316588e-17);
    public static readonly DoubleWord HalfSqrtPi = new(0.886226925452758, -3.8332932499128993e-17);
    public static readonly DoubleWord InverseSqrtPi = new(0.5641895835477563, 7.66772980658294e-18);
    public static readonly DoubleWord InverseSqrtTwoPi = new(0.3989422804014327, -2.49232720227773e-17);
    public static readonly DoubleWord SqrtTwo = new(1.4142135623730951, -9.667293313452913e-17);
    public static readonly DoubleWord InverseSqrtTwo = new(0.7071067811865476, -4.833646656726457e-17);
    public static readonly TripleWord Ln2Triple =
        new(0.6931471805599453, 2.3190468138462996e-17, 5.707708438416212e-34);
    public static readonly TripleWord EulerGammaTriple =
        new(0.5772156649015329, -4.942915152430645e-18, -2.322111740706957e-34);
}
