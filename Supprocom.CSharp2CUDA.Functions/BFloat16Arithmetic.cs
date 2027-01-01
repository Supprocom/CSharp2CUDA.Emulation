namespace Supprocom.CSharp2CUDA.Functions;

internal readonly struct BFloat16Arithmetic : IComplexArithmetic<BFloat16Operand>
{
    // UGG override: UGG7001
    // Why: IEEE 754 bfloat16 sign and magnitude masks and canonical special-value bit patterns preserve exact sign bits in copysign.
    private const ushort
        SignMask = 0x8000,
        MagnitudeMask = 0x7FFF,
        OneBits = 0x3F80,
        InfBits = 0x7F80;

    public static BFloat16Operand Zero => new(new BFloat16(0));

    public static BFloat16Operand One => new(new BFloat16(OneBits));

    public static BFloat16Operand PositiveInfinity => new(new BFloat16(InfBits));

    // UGG override: UGG7001
    // Why: bfloat16 exponent bound (max_exponent - 1 = 127).
    public static int MaxExponent => 127;

    public static bool AreEqual(BFloat16Operand left, BFloat16Operand right) => left.Value == right.Value;

    public static bool IsNaN(BFloat16Operand value) => float.IsNaN(value.Value.ToSingle());

    public static bool IsInfinity(BFloat16Operand value) => float.IsInfinity(value.Value.ToSingle());

    public static bool IsFinite(BFloat16Operand value) => float.IsFinite(value.Value.ToSingle());

    public static BFloat16Operand Abs(BFloat16Operand value) =>
        new(BFloat16.FromSingle(MathF.Abs(value.Value.ToSingle())));

    public static BFloat16Operand CopySign(BFloat16Operand magnitude, BFloat16Operand sign) =>
        new(new BFloat16((ushort)((magnitude.Value.Bits & MagnitudeMask) | (sign.Value.Bits & SignMask))));

    public static double ToDouble(BFloat16Operand value) => value.Value.ToSingle();

    // Through single precision, as CUDA's scalbnf result is.
    public static BFloat16Operand FromDouble(double value) => new(BFloat16.FromSingle((float)value));
}
