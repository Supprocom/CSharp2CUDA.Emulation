using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>CudaFloat's arithmetic in the four rounding directions.</summary>
public sealed class SingleRoundingTests() : RoundingTests(Format.Single, [.. Reference.SingleEdges.Select(x => (double)x)])
{
    private protected override double Value(ulong bits) => BitConverter.UInt32BitsToSingle((uint)(bits >> 32));

    private protected override double Next(double x, int steps) =>
        BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits((float)x) + steps);

    private protected override double AddOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__fadd_rn((float)x, (float)y),
        Rounding.TowardZero => CudaFloat.__fadd_rz((float)x, (float)y),
        Rounding.Up => CudaFloat.__fadd_ru((float)x, (float)y),
        _ => CudaFloat.__fadd_rd((float)x, (float)y),
    };

    private protected override double SubtractOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__fsub_rn((float)x, (float)y),
        Rounding.TowardZero => CudaFloat.__fsub_rz((float)x, (float)y),
        Rounding.Up => CudaFloat.__fsub_ru((float)x, (float)y),
        _ => CudaFloat.__fsub_rd((float)x, (float)y),
    };

    private protected override double MultiplyOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__fmul_rn((float)x, (float)y),
        Rounding.TowardZero => CudaFloat.__fmul_rz((float)x, (float)y),
        Rounding.Up => CudaFloat.__fmul_ru((float)x, (float)y),
        _ => CudaFloat.__fmul_rd((float)x, (float)y),
    };

    private protected override double QuotientOf(Rounding mode, double x, double y) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__fdiv_rn((float)x, (float)y),
        Rounding.TowardZero => CudaFloat.__fdiv_rz((float)x, (float)y),
        Rounding.Up => CudaFloat.__fdiv_ru((float)x, (float)y),
        _ => CudaFloat.__fdiv_rd((float)x, (float)y),
    };

    private protected override double ReciprocalOf(Rounding mode, double x) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__frcp_rn((float)x),
        Rounding.TowardZero => CudaFloat.__frcp_rz((float)x),
        Rounding.Up => CudaFloat.__frcp_ru((float)x),
        _ => CudaFloat.__frcp_rd((float)x),
    };

    private protected override double RootOf(Rounding mode, double x) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__fsqrt_rn((float)x),
        Rounding.TowardZero => CudaFloat.__fsqrt_rz((float)x),
        Rounding.Up => CudaFloat.__fsqrt_ru((float)x),
        _ => CudaFloat.__fsqrt_rd((float)x),
    };

    private protected override double FusedOf(Rounding mode, double x, double y, double z) => mode switch
    {
        Rounding.NearestEven => CudaFloat.__fmaf_rn((float)x, (float)y, (float)z),
        Rounding.TowardZero => CudaFloat.__fmaf_rz((float)x, (float)y, (float)z),
        Rounding.Up => CudaFloat.__fmaf_ru((float)x, (float)y, (float)z),
        _ => CudaFloat.__fmaf_rd((float)x, (float)y, (float)z),
    };

    [Fact]
    public void ReciprocalSquareRoot()
    {
        var values = Cases(7, (a, _) => (Value(a), 0, 0)).Select(c => c.X);
        foreach (var x in values.SelectMany(x => new[] { x, Math.Abs(x) }))
        {
            var result = CudaFloat.__frsqrt_rn((float)x);
            if (!(x > 0) || double.IsInfinity(x))
            {
                Reference.Same(1 / MathF.Sqrt((float)x), result);
            }
            else
            {
                CheckRoot(result, Rounding.NearestEven, Number.Of(x), reciprocal: true);
            }
        }
    }
}
