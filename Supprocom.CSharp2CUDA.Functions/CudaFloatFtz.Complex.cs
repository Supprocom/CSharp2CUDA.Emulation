namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaFloatFtz
{
    /// <summary>Adds two single-precision complex numbers with denormals flushed to signed zero.</summary>
    /// <remarks>
    /// <para>Result: exact per IEEE 754 binary32 addition of each component after flushing denormal inputs and results.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCaddf")]
    public static float2 cuCaddf(float2 x, float2 y)
    {
        var real = Flush(Flush(x.x) + Flush(y.x));
        var imag = Flush(Flush(x.y) + Flush(y.y));
        return new float2 { x = real, y = imag };
    }

    /// <summary>Subtracts two single-precision complex numbers with denormals flushed to signed zero.</summary>
    /// <remarks>
    /// <para>Result: exact per IEEE 754 binary32 subtraction of each component after flushing denormal inputs and results.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCsubf")]
    public static float2 cuCsubf(float2 x, float2 y)
    {
        var real = Flush(Flush(x.x) - Flush(y.x));
        var imag = Flush(Flush(x.y) - Flush(y.y));
        return new float2 { x = real, y = imag };
    }

    /// <summary>Multiplies two single-precision complex numbers using HIP's operation order without fusing, flushing denormals.</summary>
    /// <remarks>
    /// <para>Result: each operation rounded once in HIP's order without FMA, flushing denormal inputs, intermediate products, and results; CUDA documents no formula, so a compiler that fuses operations can give other last digits.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCmulf")]
    public static float2 cuCmulf(float2 x, float2 y)
    {
        var px = Flush(x.x);
        var py = Flush(x.y);
        var qx = Flush(y.x);
        var qy = Flush(y.y);
        var xx = Flush(px * qx);
        var yy = Flush(py * qy);
        var yx = Flush(py * qx);
        var xy = Flush(px * qy);
        var real = Flush(xx - yy);
        var imag = Flush(yx + xy);
        return new float2 { x = real, y = imag };
    }

    /// <summary>Divides two single-precision complex numbers with denormals flushed to signed zero.</summary>
    /// <remarks>
    /// <para>Result: flushes the four inputs, computes the correctly rounded (ties to even) quotient for finite inputs with a non-zero divisor (or the plain HIP formula, not promised, otherwise), and flushes the results. CUDA documents neither formula nor error.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCdivf")]
    public static float2 cuCdivf(float2 x, float2 y)
    {
        var flushedX = new float2 { x = Flush(x.x), y = Flush(x.y) };
        var flushedY = new float2 { x = Flush(y.x), y = Flush(y.y) };
        var result = CudaFloat.cuCdivf(flushedX, flushedY);
        return new float2 { x = Flush(result.x), y = Flush(result.y) };
    }

    /// <summary>Computes p * q + r for single-precision complex numbers using HIP's operation order without fusing, flushing denormals.</summary>
    /// <remarks>
    /// <para>Result: each operation rounded once in HIP's order without FMA, flushing denormal inputs, intermediate products, and results; CUDA documents no formula, so a compiler that fuses operations can give other last digits.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCfmaf")]
    public static float2 cuCfmaf(float2 p, float2 q, float2 r)
    {
        var px = Flush(p.x);
        var py = Flush(p.y);
        var qx = Flush(q.x);
        var qy = Flush(q.y);
        var rx = Flush(r.x);
        var ry = Flush(r.y);
        var pqReal = Flush(px * qx);
        var real = Flush(pqReal + rx);
        var pqImag = Flush(qx * py);
        var imag = Flush(pqImag + ry);
        var pyy = Flush(py * qy);
        real = Flush(-pyy + real);
        var pxy = Flush(px * qy);
        imag = Flush(pxy + imag);
        return new float2 { x = real, y = imag };
    }

    /// <summary>Returns the magnitude of a single-precision complex number via <see cref="hypotf"/> with denormals flushed.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded root of the exact sum of squares with denormals flushed; infinity wins over NaN.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT), HIPIFY cuComplex API table, and CORE-MATH hypotf.</para>
    /// </remarks>
    [CudaName("cuCabsf")]
    public static float cuCabsf(float2 z) => hypotf(z.x, z.y);

    /// <summary>Converts a double-precision complex number to single precision, flushing denormal float results.</summary>
    /// <remarks>
    /// <para>Result: exact IEEE 754 binary64-to-binary32 rounding (ties to even) of each component, with denormal results flushed to signed zero.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuComplexDoubleToFloat")]
    public static float2 cuComplexDoubleToFloat(double2 z)
    {
        var converted = CudaFloat.cuComplexDoubleToFloat(z);
        return new float2 { x = Flush(converted.x), y = Flush(converted.y) };
    }

    /// <summary>Converts a single-precision complex number to double precision, flushing denormal float inputs.</summary>
    /// <remarks>
    /// <para>Result: flushes denormal float inputs to signed zero and widens each component exactly to IEEE 754 binary64.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuComplexFloatToDouble")]
    public static double2 cuComplexFloatToDouble(float2 z) =>
        new() { x = Flush(z.x), y = Flush(z.y) };
}
