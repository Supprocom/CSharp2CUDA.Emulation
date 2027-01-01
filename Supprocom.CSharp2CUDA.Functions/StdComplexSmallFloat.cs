namespace Supprocom.CSharp2CUDA.Functions;

// Formulas follow C23 Annex G.5.2 and NVIDIA/cccl complex.h (Apache-2.0 WITH LLVM-exception).
internal static class StdComplexSmallFloat
{
    // UGG override: UGG7001
    // Why: the IEEE 754 binary16 sign mask preserves every bit but the sign in negation.
    private const ushort SignMask = 0x8000;

    internal static Half NegateHalf(Half value) =>
        BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(value) ^ SignMask));

    internal static CudaComplexHalf MultiplyHalf(Half a, Half b, Half c, Half d)
    {
        var (x, y) = StdComplexArithmetic<Half, IeeeArithmetic<Half>>.Multiply(a, b, c, d);
        return new CudaComplexHalf(x, y);
    }

    internal static CudaComplexBFloat16 MultiplyBFloat16(BFloat16 a, BFloat16 b, BFloat16 c, BFloat16 d)
    {
        var (x, y) = StdComplexArithmetic<BFloat16Operand, BFloat16Arithmetic>.Multiply(new(a), new(b), new(c), new(d));
        return new CudaComplexBFloat16(x.Value, y.Value);
    }

    internal static CudaComplexHalf DivideHalf(Half a, Half b, Half c, Half d)
    {
        var (x, y) = StdComplexArithmetic<Half, IeeeArithmetic<Half>>.Divide(a, b, c, d);
        return new CudaComplexHalf(x, y);
    }

    internal static CudaComplexBFloat16 DivideBFloat16(BFloat16 a, BFloat16 b, BFloat16 c, BFloat16 d)
    {
        var (x, y) = StdComplexArithmetic<BFloat16Operand, BFloat16Arithmetic>.Divide(new(a), new(b), new(c), new(d));
        return new CudaComplexBFloat16(x.Value, y.Value);
    }

    internal static Half NormHalf(CudaComplexHalf z) =>
        StdComplexArithmetic<Half, IeeeArithmetic<Half>>.Norm(z.real(), z.imag());

    internal static BFloat16 NormBFloat16(CudaComplexBFloat16 z) =>
        StdComplexArithmetic<BFloat16Operand, BFloat16Arithmetic>.Norm(new(z.real()), new(z.imag())).Value;

    internal static CudaComplexHalf ProjHalf(CudaComplexHalf z)
    {
        var (x, y) = StdComplexArithmetic<Half, IeeeArithmetic<Half>>.Proj(z.real(), z.imag());
        return new CudaComplexHalf(x, y);
    }

    internal static CudaComplexBFloat16 ProjBFloat16(CudaComplexBFloat16 z)
    {
        var (x, y) = StdComplexArithmetic<BFloat16Operand, BFloat16Arithmetic>.Proj(new(z.real()), new(z.imag()));
        return new CudaComplexBFloat16(x.Value, y.Value);
    }

    internal static CudaComplexHalf PolarHalf(Half rho, Half theta) =>
        (CudaComplexHalf)StdComplexSingle.Polar((float)rho, (float)theta);

    internal static CudaComplexBFloat16 PolarBFloat16(BFloat16 rho, BFloat16 theta) =>
        (CudaComplexBFloat16)StdComplexSingle.Polar(rho.ToSingle(), theta.ToSingle());

    internal static CudaComplexBFloat16 BFloat16FromFloat(CudaComplexFloat value) =>
        new(BFloat16.FromSingle(value.real()), BFloat16.FromSingle(value.imag()));

    internal static CudaComplexBFloat16 BFloat16FromDouble(CudaComplexDouble value) =>
        new((BFloat16)value.real(), (BFloat16)value.imag());
}
