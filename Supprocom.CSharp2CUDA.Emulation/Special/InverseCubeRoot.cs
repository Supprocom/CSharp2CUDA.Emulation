namespace Supprocom.CSharp2CUDA.Emulation.Special;

// 1 / cube root of x: Newton's method for y^-3 = m, then one step with the residual in double-double.
internal static class InverseCubeRoot
{
    // 4/3 of the exponent bias as bits, so that StartBits - bits(m)/3 starts Newton near m^(-1/3).
    private const long
        StartBits = 0x5540000000000000; // (4 / 3) * (1023 << 52)

    // UGG override: UGG7001
    // Why: the start is within 9 %, and each Newton step squares the relative error and doubles it,
    // so five steps leave less than 2^-53.
    private const int
        NewtonSteps = 5;

    public static double Evaluate(double x)
    {
        if (x == 0 || !double.IsFinite(x))
        {
            return 1 / x;
        }

        var magnitude = Scaled.Of(DoubleWord.Of(Math.Abs(x))).Normalized();
        var third = (int)Math.Floor(magnitude.Exponent / 3.0);
        var m = magnitude.Value.High * Scaled.PowerOfTwo(magnitude.Exponent - (3 * third));
        var y = BitConverter.Int64BitsToDouble(StartBits - (BitConverter.DoubleToInt64Bits(m) / 3));
        for (var i = 0; i < NewtonSteps; i++)
        {
            y += y * Math.FusedMultiplyAdd(-m * y, y * y, 1) / 3;
        }

        // 1 - m * y^3, where the subtraction from 1 is exact.
        var cube = DoubleWord.Product(y, y) * y * m;
        var residual = 1 - cube.High - cube.Low;
        var result = y + (y * residual / 3);
        return Math.CopySign(result * Scaled.PowerOfTwo(-third), x);
    }
}
