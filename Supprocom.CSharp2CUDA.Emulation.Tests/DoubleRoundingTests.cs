using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>CudaCalls's double arithmetic in the four rounding directions.</summary>
public sealed class DoubleRoundingTests() : RoundingTests(Format.Double, Reference.DoubleEdges)
{
    private protected override double Value(ulong bits) => BitConverter.UInt64BitsToDouble(bits);

    private protected override double Next(double x, int steps) =>
        BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(x) + steps);

    private protected override double AddOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__dadd_rn(x, y),
        Rounding.TowardZero => CudaCalls.__dadd_rz(x, y),
        Rounding.Up => CudaCalls.__dadd_ru(x, y),
        _ => CudaCalls.__dadd_rd(x, y),
    };

    private protected override double SubtractOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__dsub_rn(x, y),
        Rounding.TowardZero => CudaCalls.__dsub_rz(x, y),
        Rounding.Up => CudaCalls.__dsub_ru(x, y),
        _ => CudaCalls.__dsub_rd(x, y),
    };

    private protected override double MultiplyOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__dmul_rn(x, y),
        Rounding.TowardZero => CudaCalls.__dmul_rz(x, y),
        Rounding.Up => CudaCalls.__dmul_ru(x, y),
        _ => CudaCalls.__dmul_rd(x, y),
    };

    private protected override double QuotientOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__ddiv_rn(x, y),
        Rounding.TowardZero => CudaCalls.__ddiv_rz(x, y),
        Rounding.Up => CudaCalls.__ddiv_ru(x, y),
        _ => CudaCalls.__ddiv_rd(x, y),
    };

    private protected override double ReciprocalOf(Rounding mode, double x) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__drcp_rn(x),
        Rounding.TowardZero => CudaCalls.__drcp_rz(x),
        Rounding.Up => CudaCalls.__drcp_ru(x),
        _ => CudaCalls.__drcp_rd(x),
    };

    private protected override double RootOf(Rounding mode, double x) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__dsqrt_rn(x),
        Rounding.TowardZero => CudaCalls.__dsqrt_rz(x),
        Rounding.Up => CudaCalls.__dsqrt_ru(x),
        _ => CudaCalls.__dsqrt_rd(x),
    };

    private protected override double FusedOf(Rounding mode, double x, double y, double z) => mode switch
    {
        Rounding.NearestEven => CudaCalls.__fma_rn(x, y, z),
        Rounding.TowardZero => CudaCalls.__fma_rz(x, y, z),
        Rounding.Up => CudaCalls.__fma_ru(x, y, z),
        _ => CudaCalls.__fma_rd(x, y, z),
    };

    [Fact]
    public void RootOfTwoInEveryDirection()
    {
        Reference.Same(1.4142135623730951, CudaCalls.__dsqrt_rn(2));
        Reference.Same(1.4142135623730949, CudaCalls.__dsqrt_rz(2));
        Reference.Same(1.4142135623730951, CudaCalls.__dsqrt_ru(2));
        Reference.Same(1.4142135623730949, CudaCalls.__dsqrt_rd(2));
    }
}
