using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

internal readonly struct IeeeArithmetic<T> : IComplexArithmetic<T>
    where T : struct, IBinaryFloatingPointIeee754<T>, IMinMaxValue<T>
{
    public static T Zero => T.Zero;

    public static T One => T.One;

    public static T PositiveInfinity => T.PositiveInfinity;

    public static int MaxExponent { get; } = CudaCalls.ilogb(double.CreateTruncating(T.MaxValue));

    public static bool AreEqual(T left, T right) => left == right;

    public static bool IsNaN(T value) => T.IsNaN(value);

    public static bool IsInfinity(T value) => T.IsInfinity(value);

    public static bool IsFinite(T value) => T.IsFinite(value);

    public static T Abs(T value) => T.Abs(value);

    public static T CopySign(T magnitude, T sign) => T.CopySign(magnitude, sign);

    public static double ToDouble(T value) => double.CreateTruncating(value);

    public static T FromDouble(double value) => T.CreateTruncating(value);
}
