namespace Supprocom.CSharp2CUDA.Functions;

internal readonly struct DoubleReal : IComplexReal<double, CudaComplexDouble>
{
    // UGG override: UGG7001
    // Why: scaling above DBL_MAX/4 keeps the complex square root from overflowing.
    public static double SqrtHugeThreshold => 4.494232837155789e307;

    // UGG override: UGG7001
    // Why: scaling below the smallest normal binary64 number keeps the complex square root from losing precision.
    public static double SqrtTinyThreshold => 2.2250738585072014e-308;

    // UGG override: UGG7001
    // Why: even exponent shifts let the square root halve the scale exponent exactly.
    public static int SqrtTinyScaleUp => 54;

    // UGG override: UGG7001
    // Why: half of SqrtTinyScaleUp, negated.
    public static int SqrtTinyScaleDown => -27;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double HullBCrossover => 0.6417;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double BigThreshold => 1e150;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double TinyThreshold => 1e-150;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double AtanhTinyThreshold => 1e-100;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double SubnormalAm1Threshold => 1e-100;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double TanhLargeThreshold => 19.5;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary64 overflow/underflow guards.
    public static double TanhUnderflowThreshold => 373.0;

    public static CudaComplexDouble Create(double real, double imag) => new(real, imag);

    public static double Real(CudaComplexDouble value) => value.real();

    public static double Imag(CudaComplexDouble value) => value.imag();

    public static double Exp(double x) => CudaCalls.exp(x);

    public static double Log(double x) => CudaCalls.log(x);

    public static double Log1P(double x) => CudaCalls.log1p(x);

    public static double Sin(double x) => CudaCalls.sin(x);

    public static double Cos(double x) => CudaCalls.cos(x);

    public static double Tan(double x) => CudaCalls.tan(x);

    public static double Sinh(double x) => CudaCalls.sinh(x);

    public static double Cosh(double x) => CudaCalls.cosh(x);

    public static double Asin(double x) => CudaCalls.asin(x);

    public static double Acos(double x) => CudaCalls.acos(x);

    public static double Hypot(double x, double y) => CudaCalls.hypot(x, y);

    public static double Atan2(double y, double x) => CudaCalls.atan2(y, x);

    public static double ScaleB(double x, int exponent) => CudaCalls.scalbn(x, exponent);
}
