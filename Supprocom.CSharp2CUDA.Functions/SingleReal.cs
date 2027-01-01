namespace Supprocom.CSharp2CUDA.Functions;

internal readonly struct SingleReal : IComplexReal<float, CudaComplexFloat>
{
    // UGG override: UGG7001
    // Why: scaling above FLT_MAX/4 keeps the complex square root from overflowing.
    public static float SqrtHugeThreshold => 8.507059e37f;

    // UGG override: UGG7001
    // Why: scaling below the smallest normal binary32 number keeps the complex square root from losing precision.
    public static float SqrtTinyThreshold => 1.17549435e-38f;

    // UGG override: UGG7001
    // Why: even exponent shifts let the square root halve the scale exponent exactly.
    public static int SqrtTinyScaleUp => 26;

    // UGG override: UGG7001
    // Why: half of SqrtTinyScaleUp, negated.
    public static int SqrtTinyScaleDown => -13;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float HullBCrossover => 0.6417f;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float BigThreshold => 1e18f;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float TinyThreshold => 1e-18f;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float AtanhTinyThreshold => 1e-14f;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float SubnormalAm1Threshold => 1e-20f;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float TanhLargeThreshold => 9.5f;

    // UGG override: UGG7001
    // Why: Hull-Fairgrieve-Tang (1994) region boundaries and binary32 overflow/underflow guards.
    public static float TanhUnderflowThreshold => 52.0f;

    public static CudaComplexFloat Create(float real, float imag) => new(real, imag);

    public static float Real(CudaComplexFloat value) => value.real();

    public static float Imag(CudaComplexFloat value) => value.imag();

    public static float Exp(float x) => CudaFloat.expf(x);

    public static float Log(float x) => CudaFloat.logf(x);

    public static float Log1P(float x) => CudaFloat.log1pf(x);

    public static float Sin(float x) => CudaFloat.sinf(x);

    public static float Cos(float x) => CudaFloat.cosf(x);

    public static float Tan(float x) => CudaFloat.tanf(x);

    public static float Sinh(float x) => CudaFloat.sinhf(x);

    public static float Cosh(float x) => CudaFloat.coshf(x);

    public static float Asin(float x) => CudaFloat.asinf(x);

    public static float Acos(float x) => CudaFloat.acosf(x);

    public static float Hypot(float x, float y) => CudaFloat.hypotf(x, y);

    public static float Atan2(float y, float x) => CudaFloat.atan2f(y, x);

    public static float ScaleB(float x, int exponent) => CudaCalls.scalbnf(x, exponent);
}
