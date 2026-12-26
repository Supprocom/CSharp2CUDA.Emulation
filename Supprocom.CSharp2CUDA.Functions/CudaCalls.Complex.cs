namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Returns the real part of a single-precision complex number.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCrealf")]
    public static float cuCrealf(float2 z) => z.x;

    /// <summary>Returns the imaginary part of a single-precision complex number.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCimagf")]
    public static float cuCimagf(float2 z) => z.y;

    /// <summary>Returns the complex conjugate of a single-precision complex number by flipping the sign bit of the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuConjf")]
    public static float2 cuConjf(float2 z) => new() { x = z.x, y = -z.y };

    /// <summary>Constructs a single-precision complex number from its real and imaginary parts.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("make_cuFloatComplex")]
    public static float2 make_cuFloatComplex(float r, float i) => new() { x = r, y = i };

    /// <summary>Constructs a single-precision complex number from its real and imaginary parts.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("make_cuComplex")]
    public static float2 make_cuComplex(float x, float y) => new() { x = x, y = y };

    /// <summary>Constructs a double-precision complex number from its real and imaginary parts.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("make_cuDoubleComplex")]
    public static double2 make_cuDoubleComplex(double r, double i) => new() { x = r, y = i };

    /// <summary>Returns the real part of a double-precision complex number.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCreal")]
    public static double cuCreal(double2 z) => z.x;

    /// <summary>Returns the imaginary part of a double-precision complex number.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCimag")]
    public static double cuCimag(double2 z) => z.y;

    /// <summary>Returns the complex conjugate of a double-precision complex number by flipping the sign bit of the imaginary part.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuConj")]
    public static double2 cuConj(double2 z) => new() { x = z.x, y = -z.y };

    /// <summary>Adds two double-precision complex numbers.</summary>
    /// <remarks>
    /// <para>Result: exact per IEEE 754 binary64 addition of each component.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCadd")]
    public static double2 cuCadd(double2 x, double2 y) => new() { x = x.x + y.x, y = x.y + y.y };

    /// <summary>Subtracts two double-precision complex numbers.</summary>
    /// <remarks>
    /// <para>Result: exact per IEEE 754 binary64 subtraction of each component.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCsub")]
    public static double2 cuCsub(double2 x, double2 y) => new() { x = x.x - y.x, y = x.y - y.y };

    /// <summary>Multiplies two double-precision complex numbers using HIP's operation order without fusing.</summary>
    /// <remarks>
    /// <para>Result: each operation rounded once in HIP's order without FMA; CUDA documents no formula, so a compiler that fuses operations can give other last digits.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCmul")]
    public static double2 cuCmul(double2 x, double2 y)
    {
        var xx = x.x * y.x;
        var yy = x.y * y.y;
        var yx = x.y * y.x;
        var xy = x.x * y.y;
        var real = xx - yy;
        var imag = yx + xy;
        return new double2 { x = real, y = imag };
    }

    /// <summary>Divides two double-precision complex numbers.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (ties to even) for finite inputs with a non-zero divisor; for non-finite inputs or a zero divisor the plain HIP formula is used and is not promised. CUDA documents neither formula nor error.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCdiv")]
    public static double2 cuCdiv(double2 x, double2 y) => ComplexDivision.DivideDouble(x, y);

    /// <summary>Computes p * q + r for double-precision complex numbers using HIP's operation order without fusing.</summary>
    /// <remarks>
    /// <para>Result: each operation rounded once in HIP's order without FMA; CUDA documents no formula, so a compiler that fuses operations can give other last digits.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT) and HIPIFY cuComplex API table.</para>
    /// </remarks>
    [CudaName("cuCfma")]
    public static double2 cuCfma(double2 p, double2 q, double2 r)
    {
        var pqReal = p.x * q.x;
        var real = pqReal + r.x;
        var pqImag = q.x * p.y;
        var imag = pqImag + r.y;
        var pyy = p.y * q.y;
        real = -pyy + real;
        var pxy = p.x * q.y;
        imag = pxy + imag;
        return new double2 { x = real, y = imag };
    }

    /// <summary>Returns the magnitude of a double-precision complex number via <see cref="hypot"/>.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded root of the exact sum of squares; infinity wins over NaN.</para>
    /// <para>Source: AMD HIP hipamd/include/hip/amd_detail/amd_hip_complex.h (MIT), HIPIFY cuComplex API table, and CORE-MATH hypot.</para>
    /// </remarks>
    [CudaName("cuCabs")]
    public static double cuCabs(double2 z) => hypot(z.x, z.y);
}
