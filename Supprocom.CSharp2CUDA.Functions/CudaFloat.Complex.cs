namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaFloat
{
    /// <summary>Adds two single-precision complex numbers.</summary>
    /// <remarks>
    /// <para>Result: exact per IEEE 754 binary32 addition of each component.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCaddf")]
    public static float2 cuCaddf(float2 x, float2 y) => new() { x = x.x + y.x, y = x.y + y.y };

    /// <summary>Subtracts two single-precision complex numbers.</summary>
    /// <remarks>
    /// <para>Result: exact per IEEE 754 binary32 subtraction of each component.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCsubf")]
    public static float2 cuCsubf(float2 x, float2 y) => new() { x = x.x - y.x, y = x.y - y.y };

    /// <summary>Multiplies two single-precision complex numbers using HIP's operation order without fusing.</summary>
    /// <remarks>
    /// <para>Result: each operation rounded once in HIP's order without FMA; CUDA documents no formula, so a compiler that fuses operations can give other last digits.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCmulf")]
    public static float2 cuCmulf(float2 x, float2 y)
    {
        var xx = x.x * y.x;
        var yy = x.y * y.y;
        var yx = x.y * y.x;
        var xy = x.x * y.y;
        var real = xx - yy;
        var imag = yx + xy;
        return new float2 { x = real, y = imag };
    }

    /// <summary>Divides two single-precision complex numbers.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (ties to even) for finite inputs with a non-zero divisor; for non-finite inputs or a zero divisor the plain HIP formula is used and is not promised. CUDA documents neither formula nor error.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCdivf")]
    public static float2 cuCdivf(float2 x, float2 y) => ComplexDivision.DivideSingle(x, y);

    /// <summary>Computes p * q + r for single-precision complex numbers using HIP's operation order without fusing.</summary>
    /// <remarks>
    /// <para>Result: each operation rounded once in HIP's order without FMA; CUDA documents no formula, so a compiler that fuses operations can give other last digits.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCfmaf")]
    public static float2 cuCfmaf(float2 p, float2 q, float2 r)
    {
        var pqReal = p.x * q.x;
        var real = pqReal + r.x;
        var pqImag = q.x * p.y;
        var imag = pqImag + r.y;
        var pyy = p.y * q.y;
        real = -pyy + real;
        var pxy = p.x * q.y;
        imag = pxy + imag;
        return new float2 { x = real, y = imag };
    }

    /// <summary>Returns the magnitude of a single-precision complex number via <see cref="hypotf"/>.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded root of the exact sum of squares; infinity wins over NaN.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT), HIPIFY cuComplex API table, and CORE-MATH hypotf.</para>
    /// </remarks>
    [CudaName("cuCabsf")]
    public static float cuCabsf(float2 z) => hypotf(z.x, z.y);

    /// <summary>Converts a double-precision complex number to single precision.</summary>
    /// <remarks>
    /// <para>Result: exact IEEE 754 binary64-to-binary32 rounding (ties to even) of each component.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuComplexDoubleToFloat")]
    public static float2 cuComplexDoubleToFloat(double2 z) => new() { x = (float)z.x, y = (float)z.y };

    /// <summary>Converts a single-precision complex number to double precision.</summary>
    /// <remarks>
    /// <para>Result: exact widening of each component to IEEE 754 binary64.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuComplexFloatToDouble")]
    public static double2 cuComplexFloatToDouble(float2 z) => new() { x = z.x, y = z.y };
}
