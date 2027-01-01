namespace Supprocom.CSharp2CUDA.Functions;

// What multiply, divide, norm and proj need of a precision beyond the four operations.
internal interface IComplexArithmetic<T>
    where T : struct
{
    static abstract T Zero { get; }

    static abstract T One { get; }

    static abstract T PositiveInfinity { get; }

    static abstract int MaxExponent { get; }

    static abstract bool AreEqual(T left, T right);

    static abstract bool IsNaN(T value);

    static abstract bool IsInfinity(T value);

    static abstract bool IsFinite(T value);

    static abstract T Abs(T value);

    static abstract T CopySign(T magnitude, T sign);

    static abstract double ToDouble(T value);

    static abstract T FromDouble(double value);
}
