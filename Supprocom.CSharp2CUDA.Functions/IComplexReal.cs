namespace Supprocom.CSharp2CUDA.Functions;

// The functions and thresholds that differ between the precisions.
internal interface IComplexReal<T, TComplex>
    where T : struct
    where TComplex : struct
{
    static abstract T SqrtHugeThreshold { get; }

    static abstract T SqrtTinyThreshold { get; }

    static abstract int SqrtTinyScaleUp { get; }

    static abstract int SqrtTinyScaleDown { get; }

    static abstract T HullBCrossover { get; }

    static abstract T BigThreshold { get; }

    static abstract T TinyThreshold { get; }

    static abstract T AtanhTinyThreshold { get; }

    static abstract T SubnormalAm1Threshold { get; }

    static abstract T TanhLargeThreshold { get; }

    static abstract T TanhUnderflowThreshold { get; }

    static abstract TComplex Create(T real, T imag);

    static abstract T Real(TComplex value);

    static abstract T Imag(TComplex value);

    static abstract T Exp(T x);

    static abstract T Log(T x);

    static abstract T Log1P(T x);

    static abstract T Sin(T x);

    static abstract T Cos(T x);

    static abstract T Tan(T x);

    static abstract T Sinh(T x);

    static abstract T Cosh(T x);

    static abstract T Asin(T x);

    static abstract T Acos(T x);

    static abstract T Hypot(T x, T y);

    static abstract T Atan2(T y, T x);

    static abstract T ScaleB(T x, int exponent);
}
