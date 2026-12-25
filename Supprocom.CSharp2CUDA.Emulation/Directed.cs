namespace Supprocom.CSharp2CUDA.Emulation;

// The operations in a given rounding direction. Infinities and NaNs, and the zeros of a product, a quotient and
// a root, come out the same in every direction, so the processor's operation gives them. Every other result is
// worked out exactly in integers and rounded once. A float is exactly a double, so both formats share the work.
internal static class Directed
{
    public static float Add(float x, float y, ExactRounding.Mode mode) =>
        float.IsFinite(x) && float.IsFinite(y)
            ? ExactValue.Sum(ExactValue.Of(x), ExactValue.Of(y), mode).ToSingle(mode)
            : x + y;

    public static double Add(double x, double y, ExactRounding.Mode mode) =>
        double.IsFinite(x) && double.IsFinite(y)
            ? ExactValue.Sum(ExactValue.Of(x), ExactValue.Of(y), mode).ToDouble(mode)
            : x + y;

    public static float Multiply(float x, float y, ExactRounding.Mode mode) =>
        float.IsFinite(x) && float.IsFinite(y) && x != 0 && y != 0
            ? ExactValue.Product(x, y).ToSingle(mode)
            : x * y;

    public static double Multiply(double x, double y, ExactRounding.Mode mode) =>
        double.IsFinite(x) && double.IsFinite(y) && x != 0 && y != 0
            ? ExactValue.Product(x, y).ToDouble(mode)
            : x * y;

    public static float Divide(float x, float y, ExactRounding.Mode mode) =>
        float.IsFinite(x) && float.IsFinite(y) && x != 0 && y != 0
            ? ExactValue.Quotient(x, y).ToSingle(mode)
            : x / y;

    public static double Divide(double x, double y, ExactRounding.Mode mode) =>
        double.IsFinite(x) && double.IsFinite(y) && x != 0 && y != 0
            ? ExactValue.Quotient(x, y).ToDouble(mode)
            : x / y;

    public static float FusedMultiplyAdd(float x, float y, float z, ExactRounding.Mode mode) =>
        float.IsFinite(x) && float.IsFinite(y) && float.IsFinite(z)
            ? ExactValue.Sum(ExactValue.Product(x, y), ExactValue.Of(z), mode).ToSingle(mode)
            : MathF.FusedMultiplyAdd(x, y, z);

    public static double FusedMultiplyAdd(double x, double y, double z, ExactRounding.Mode mode) =>
        double.IsFinite(x) && double.IsFinite(y) && double.IsFinite(z)
            ? ExactValue.Sum(ExactValue.Product(x, y), ExactValue.Of(z), mode).ToDouble(mode)
            : Math.FusedMultiplyAdd(x, y, z);

    public static float SquareRoot(float x, ExactRounding.Mode mode) =>
        float.IsFinite(x) && x > 0 ? ExactValue.SquareRoot(x).ToSingle(mode) : MathF.Sqrt(x);

    public static double SquareRoot(double x, ExactRounding.Mode mode) =>
        double.IsFinite(x) && x > 0 ? ExactValue.SquareRoot(x).ToDouble(mode) : Math.Sqrt(x);

    public static float ReciprocalSquareRoot(float x, ExactRounding.Mode mode) =>
        float.IsFinite(x) && x > 0 ? ExactValue.ReciprocalSquareRoot(x).ToSingle(mode) : 1 / MathF.Sqrt(x);
}
