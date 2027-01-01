using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

// BFloat16 with the operator interfaces that the shared arithmetic asks for.
internal readonly struct BFloat16Operand(BFloat16 value) :
    IAdditionOperators<BFloat16Operand, BFloat16Operand, BFloat16Operand>,
    ISubtractionOperators<BFloat16Operand, BFloat16Operand, BFloat16Operand>,
    IMultiplyOperators<BFloat16Operand, BFloat16Operand, BFloat16Operand>,
    IDivisionOperators<BFloat16Operand, BFloat16Operand, BFloat16Operand>,
    IUnaryNegationOperators<BFloat16Operand, BFloat16Operand>
{
    internal BFloat16 Value { get; } = value;

    public static BFloat16Operand operator +(BFloat16Operand left, BFloat16Operand right) => new(left.Value + right.Value);

    public static BFloat16Operand operator -(BFloat16Operand left, BFloat16Operand right) => new(left.Value - right.Value);

    public static BFloat16Operand operator *(BFloat16Operand left, BFloat16Operand right) => new(left.Value * right.Value);

    public static BFloat16Operand operator /(BFloat16Operand left, BFloat16Operand right) => new(left.Value / right.Value);

    public static BFloat16Operand operator -(BFloat16Operand value) => new(-value.Value);
}
