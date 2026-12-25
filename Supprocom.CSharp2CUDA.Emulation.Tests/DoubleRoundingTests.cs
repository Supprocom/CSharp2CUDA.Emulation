using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>Cuda's double arithmetic in the four rounding directions.</summary>
public sealed class DoubleRoundingTests() : RoundingTests(Format.Double, Reference.DoubleEdges)
{
    private protected override double Value(ulong bits) => BitConverter.UInt64BitsToDouble(bits);

    private protected override double Next(double x, int steps) =>
        BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(x) + steps);

    private protected override double AddOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => Cuda.__dadd_rn(x, y),
        Rounding.TowardZero => Cuda.__dadd_rz(x, y),
        Rounding.Up => Cuda.__dadd_ru(x, y),
        _ => Cuda.__dadd_rd(x, y),
    };

    private protected override double SubtractOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => Cuda.__dsub_rn(x, y),
        Rounding.TowardZero => Cuda.__dsub_rz(x, y),
        Rounding.Up => Cuda.__dsub_ru(x, y),
        _ => Cuda.__dsub_rd(x, y),
    };

    private protected override double MultiplyOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => Cuda.__dmul_rn(x, y),
        Rounding.TowardZero => Cuda.__dmul_rz(x, y),
        Rounding.Up => Cuda.__dmul_ru(x, y),
        _ => Cuda.__dmul_rd(x, y),
    };

    private protected override double QuotientOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => Cuda.__ddiv_rn(x, y),
        Rounding.TowardZero => Cuda.__ddiv_rz(x, y),
        Rounding.Up => Cuda.__ddiv_ru(x, y),
        _ => Cuda.__ddiv_rd(x, y),
    };

    private protected override double ReciprocalOf(Rounding mode, double x) => mode switch
    {
        Rounding.NearestEven => Cuda.__drcp_rn(x),
        Rounding.TowardZero => Cuda.__drcp_rz(x),
        Rounding.Up => Cuda.__drcp_ru(x),
        _ => Cuda.__drcp_rd(x),
    };

    private protected override double RootOf(Rounding mode, double x) => mode switch
    {
        Rounding.NearestEven => Cuda.__dsqrt_rn(x),
        Rounding.TowardZero => Cuda.__dsqrt_rz(x),
        Rounding.Up => Cuda.__dsqrt_ru(x),
        _ => Cuda.__dsqrt_rd(x),
    };

    private protected override double FusedOf(Rounding mode, double x, double y, double z) => mode switch
    {
        Rounding.NearestEven => Cuda.__fma_rn(x, y, z),
        Rounding.TowardZero => Cuda.__fma_rz(x, y, z),
        Rounding.Up => Cuda.__fma_ru(x, y, z),
        _ => Cuda.__fma_rd(x, y, z),
    };

    [Fact]
    public void RootOfTwoInEveryDirection()
    {
        Reference.Same(1.4142135623730951, Cuda.__dsqrt_rn(2));
        Reference.Same(1.4142135623730949, Cuda.__dsqrt_rz(2));
        Reference.Same(1.4142135623730951, Cuda.__dsqrt_ru(2));
        Reference.Same(1.4142135623730949, Cuda.__dsqrt_rd(2));
    }
}
