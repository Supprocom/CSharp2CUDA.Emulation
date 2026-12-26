namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Positive infinity in IEEE 754 binary16 (bits 0x7C00).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_INF_FP16")]
    public static Half CUDART_INF_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x7C00);

    /// <summary>Largest finite value in IEEE 754 binary16 (bits 0x7BFF).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_MAX_NORMAL_FP16")]
    public static Half CUDART_MAX_NORMAL_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x7BFF);

    /// <summary>Smallest positive subnormal value in IEEE 754 binary16 (bits 0x0001).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_MIN_DENORM_FP16")]
    public static Half CUDART_MIN_DENORM_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x0001);

    /// <summary>Canonical quiet NaN in CUDA binary16 constants (bits 0x7FFF).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_NAN_FP16")]
    public static Half CUDART_NAN_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x7FFF);

    /// <summary>Negative zero in IEEE 754 binary16 (bits 0x8000).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_NEG_ZERO_FP16")]
    public static Half CUDART_NEG_ZERO_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x8000);

    /// <summary>One in IEEE 754 binary16 (bits 0x3C00).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_ONE_FP16")]
    public static Half CUDART_ONE_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x3C00);

    /// <summary>Positive zero in IEEE 754 binary16 (bits 0x0000).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__HALF__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_ZERO_FP16")]
    public static Half CUDART_ZERO_FP16 { get; } = BitConverter.UInt16BitsToHalf(0x0000);

    /// <summary>Positive infinity in bfloat16 (bits 0x7F80).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_INF_BF16")]
    public static BFloat16 CUDART_INF_BF16 { get; } = new(0x7F80);

    /// <summary>Largest finite value in bfloat16 (bits 0x7F7F).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_MAX_NORMAL_BF16")]
    public static BFloat16 CUDART_MAX_NORMAL_BF16 { get; } = new(0x7F7F);

    /// <summary>Smallest positive subnormal value in bfloat16 (bits 0x0001).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_MIN_DENORM_BF16")]
    public static BFloat16 CUDART_MIN_DENORM_BF16 { get; } = new(0x0001);

    /// <summary>Canonical quiet NaN in CUDA bfloat16 constants (bits 0x7FFF).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_NAN_BF16")]
    public static BFloat16 CUDART_NAN_BF16 { get; } = new(0x7FFF);

    /// <summary>Negative zero in bfloat16 (bits 0x8000).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_NEG_ZERO_BF16")]
    public static BFloat16 CUDART_NEG_ZERO_BF16 { get; } = new(0x8000);

    /// <summary>One in bfloat16 (bits 0x3F80).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_ONE_BF16")]
    public static BFloat16 CUDART_ONE_BF16 { get; } = new(0x3F80);

    /// <summary>Positive zero in bfloat16 (bits 0x0000).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API, group__CUDA__MATH__INTRINSIC__BFLOAT16__CONSTANTS.html.</para>
    /// </remarks>
    [CudaName("CUDART_ZERO_BF16")]
    public static BFloat16 CUDART_ZERO_BF16 { get; } = new(0x0000);
}
