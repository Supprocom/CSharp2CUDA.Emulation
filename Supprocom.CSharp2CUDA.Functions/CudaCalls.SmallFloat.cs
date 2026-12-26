namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Converts two raw bfloat16 values to two packed E8M0 codes (x in low byte, y in high byte).</summary>
    /// <remarks>
    /// <para>Result: exact per element; sign discarded, 0 gives 0x00, NaN gives 0xFF; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundPosInf</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP MX v1.0 §5.4.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat162raw_to_e8m0x2")]
    public static ushort __nv_cvt_bfloat162raw_to_e8m0x2(__nv_bfloat162_raw x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDoubleToE8M0(SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.x }), SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDoubleToE8M0(SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.y }), SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts two raw bfloat16 values to two packed UE5M3 codes (x in low byte, y in high byte).</summary>
    /// <remarks>
    /// <para>Result: exact per element; sign discarded before rounding; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat162raw_to_ue5m3x2")]
    public static ushort __nv_cvt_bfloat162raw_to_ue5m3x2(__nv_bfloat162_raw x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.x }), SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.y }), SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts two raw bfloat16 values to two packed FP8 codes (x in low byte, y in high byte) using nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact per element; overflow checked after rounding with unlimited exponent; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw2_to_fp8x2")]
    public static ushort __nv_cvt_bfloat16raw2_to_fp8x2(__nv_bfloat162_raw x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.x }), SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.y }), SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest));

    /// <summary>Converts a raw bfloat16 value to an E8M0 code.</summary>
    /// <remarks>
    /// <para>Result: exact; sign discarded, 0 gives 0x00, NaN gives 0xFF; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundPosInf</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP MX v1.0 §5.4.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw_to_e8m0")]
    public static byte __nv_cvt_bfloat16raw_to_e8m0(__nv_bfloat16_raw x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDoubleToE8M0(SmallFloatEncoding.BFloat16RawToDouble(x), SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts a raw bfloat16 value to an FP8 code using nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact; overflow checked after rounding with unlimited exponent; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw_to_fp8")]
    public static byte __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.BFloat16RawToDouble(x), SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a raw bfloat16 value to a UE5M3 code.</summary>
    /// <remarks>
    /// <para>Result: exact; sign discarded before rounding; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw_to_ue5m3")]
    public static byte __nv_cvt_bfloat16raw_to_ue5m3(__nv_bfloat16_raw x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.BFloat16RawToDouble(x), SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts a <see cref="double2"/> to two packed E8M0 codes (x in low byte, y in high byte) with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact per element without intermediate float rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundPosInf</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP MX v1.0 §5.4.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double2_to_e8m0x2")]
    public static ushort __nv_cvt_double2_to_e8m0x2(double2 x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDoubleToE8M0(x.x, SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDoubleToE8M0(x.y, SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts a <see cref="double2"/> to two packed FP8 codes (x in low byte, y in high byte) using single nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: exact per element without intermediate float rounding; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double2_to_fp8x2")]
    public static ushort __nv_cvt_double2_to_fp8x2(double2 x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x.x, SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x.y, SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest));

    /// <summary>Converts a <see cref="double2"/> to two packed UE5M3 codes (x in low byte, y in high byte) with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact per element without intermediate float rounding; sign discarded before rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_double2_to_ue5m3x2")]
    public static ushort __nv_cvt_double2_to_ue5m3x2(double2 x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, x.x, SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, x.y, SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts a <see cref="double"/> to an E8M0 code with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact without intermediate float rounding; sign discarded, 0 gives 0x00, NaN gives 0xFF; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundPosInf</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP MX v1.0 §5.4.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double_to_e8m0")]
    public static byte __nv_cvt_double_to_e8m0(double x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDoubleToE8M0(x, SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts a <see cref="double"/> to an FP8 code using single nearest-even rounding.</summary>
    /// <remarks>
    /// <para>Result: exact without intermediate float rounding; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double_to_fp8")]
    public static byte __nv_cvt_double_to_fp8(double x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x, SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="double"/> to a UE5M3 code with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact without intermediate float rounding; sign discarded before rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_double_to_ue5m3")]
    public static byte __nv_cvt_double_to_ue5m3(double x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, x, SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts an E8M0 code to raw bfloat16.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite codes (<c>0x00</c> gives <c>0x0040</c>, <c>0xFE</c> gives <c>0x7F00</c>); NaN (<c>0xFF</c>) yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_e8m0_to_bf16raw")]
    public static __nv_bfloat16_raw __nv_cvt_e8m0_to_bf16raw(byte x) =>
        SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeE8M0ToDouble(x));

    /// <summary>Converts two packed E8M0 codes (low byte x, high byte y) to raw bfloat16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element for all finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_e8m0x2_to_bf162raw")]
    public static __nv_bfloat162_raw __nv_cvt_e8m0x2_to_bf162raw(ushort x) => new()
    {
        x = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeE8M0ToDouble(SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts a <see cref="float2"/> to two packed E8M0 codes (x in low byte, y in high byte).</summary>
    /// <remarks>
    /// <para>Result: exact per element; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundPosInf</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP MX v1.0 §5.4.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float2_to_e8m0x2")]
    public static ushort __nv_cvt_float2_to_e8m0x2(float2 x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDoubleToE8M0(x.x, SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDoubleToE8M0(x.y, SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts a <see cref="float2"/> to two packed FP8 codes (x in low byte, y in high byte) using nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact per element; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float2_to_fp8x2")]
    public static ushort __nv_cvt_float2_to_fp8x2(float2 x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x.x, SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x.y, SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest));

    /// <summary>Converts a <see cref="float2"/> to two packed UE5M3 codes (x in low byte, y in high byte).</summary>
    /// <remarks>
    /// <para>Result: exact per element; sign discarded before rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_float2_to_ue5m3x2")]
    public static ushort __nv_cvt_float2_to_ue5m3x2(float2 x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, x.x, SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, x.y, SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts a <see cref="float"/> to an E8M0 code.</summary>
    /// <remarks>
    /// <para>Result: exact; sign discarded, 0 gives 0x00, NaN gives 0xFF; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundPosInf</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP MX v1.0 §5.4.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float_to_e8m0")]
    public static byte __nv_cvt_float_to_e8m0(float x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDoubleToE8M0(x, SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts a <see cref="float"/> to an FP8 code using nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact; overflow checked after rounding with unlimited exponent; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float_to_fp8")]
    public static byte __nv_cvt_float_to_fp8(float x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x, SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a <see cref="float"/> to a UE5M3 code.</summary>
    /// <remarks>
    /// <para>Result: exact; sign discarded before rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_float_to_ue5m3")]
    public static byte __nv_cvt_float_to_ue5m3(float x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, x, SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts an FP8 code to raw bfloat16.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite values and infinities; NaN yields NaN (payload unspecified); invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp8_to_bf16raw")]
    public static __nv_bfloat16_raw __nv_cvt_fp8_to_bf16raw(byte x, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x));

    /// <summary>Converts an FP8 code to raw binary16.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite values and infinities; NaN yields NaN (payload unspecified); invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp8_to_halfraw")]
    public static __half_raw __nv_cvt_fp8_to_halfraw(byte x, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), x));

    /// <summary>Converts two packed FP8 codes (low byte x, high byte y) to raw bfloat16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite values and infinities; NaN yields NaN (payload unspecified); invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp8x2_to_bf162raw")]
    public static __nv_bfloat162_raw __nv_cvt_fp8x2_to_bf162raw(ushort x, __nv_fp8_interpretation_t fp8_interpretation) => new()
    {
        x = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts two packed FP8 codes (low byte x, high byte y) to raw binary16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite values and infinities; NaN yields NaN (payload unspecified); invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp8x2_to_halfraw2")]
    public static __half2_raw __nv_cvt_fp8x2_to_halfraw2(ushort x, __nv_fp8_interpretation_t fp8_interpretation) => new()
    {
        x = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts two raw binary16 values to two packed UE5M3 codes (x in low byte, y in high byte).</summary>
    /// <remarks>
    /// <para>Result: exact per element; sign discarded before rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_half2raw_to_ue5m3x2")]
    public static ushort __nv_cvt_half2raw_to_ue5m3x2(__half2_raw x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.x }), SmallFloatEncoding.IsSaturate(saturate), rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.y }), SmallFloatEncoding.IsSaturate(saturate), rounding));

    /// <summary>Converts two raw binary16 values to two packed FP8 codes (x in low byte, y in high byte) using nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact per element; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw2_to_fp8x2")]
    public static ushort __nv_cvt_halfraw2_to_fp8x2(__half2_raw x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.x }), SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.y }), SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest));

    /// <summary>Converts a raw binary16 value to an FP8 code using nearest-even.</summary>
    /// <remarks>
    /// <para>Result: exact; overflow checked after rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid interpretation falls back to <c>__NV_E4M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; OCP OFP8 Rev 1.1 §5.2.1.</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw_to_fp8")]
    public static byte __nv_cvt_halfraw_to_fp8(__half_raw x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp8(fp8_interpretation), SmallFloatEncoding.HalfRawToDouble(x), SmallFloatEncoding.IsSaturate(saturate), cudaRoundMode.cudaRoundNearest);

    /// <summary>Converts a raw binary16 value to a UE5M3 code.</summary>
    /// <remarks>
    /// <para>Result: exact; sign discarded before rounding; invalid saturation falls back to <c>__NV_SATFINITE</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; CUDA Tile C++ API Ref 13.5 <c>general_principles.html</c> (lines 215–237).</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw_to_ue5m3")]
    public static byte __nv_cvt_halfraw_to_ue5m3(__half_raw x, __nv_saturation_t saturate, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.HalfRawToDouble(x), SmallFloatEncoding.IsSaturate(saturate), rounding);

    /// <summary>Converts a UE5M3 code to raw bfloat16.</summary>
    /// <remarks>
    /// <para>Result: exact for all finite codes; NaN (<c>0xFF</c>) yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_ue5m3_to_bf16raw")]
    public static __nv_bfloat16_raw __nv_cvt_ue5m3_to_bf16raw(byte x) =>
        SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, x));

    /// <summary>Converts a UE5M3 code to raw binary16.</summary>
    /// <remarks>
    /// <para>Result: exact below 65520; values ≥ 65520 yield <c>+inf</c> (<c>0x7C00</c>); NaN (<c>0xFF</c>) yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_ue5m3_to_halfraw")]
    public static __half_raw __nv_cvt_ue5m3_to_halfraw(byte x) =>
        SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, x));

    /// <summary>Converts two packed UE5M3 codes (low byte x, high byte y) to raw bfloat16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element for finite codes; NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_ue5m3x2_to_bf162raw")]
    public static __nv_bfloat162_raw __nv_cvt_ue5m3x2_to_bf162raw(ushort x) => new()
    {
        x = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts two packed UE5M3 codes (low byte x, high byte y) to raw binary16x2.</summary>
    /// <remarks>
    /// <para>Result: exact below 65520 per element; values ≥ 65520 yield <c>+inf</c> (<c>0x7C00</c>); NaN yields NaN (payload unspecified).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP8__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_ue5m3x2_to_halfraw2")]
    public static __half2_raw __nv_cvt_ue5m3x2_to_halfraw2(ushort x) => new()
    {
        x = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.UE5M3, SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts two raw bfloat16 values to two packed FP6 codes (x in low byte, y in high byte; bits 6–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact per element; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw2_to_fp6x2")]
    public static ushort __nv_cvt_bfloat16raw2_to_fp6x2(__nv_bfloat162_raw x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.x }), true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.y }), true, rounding));

    /// <summary>Converts a raw bfloat16 value to an FP6 code (bits 6–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw_to_fp6")]
    public static byte __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.BFloat16RawToDouble(x), true, rounding);

    /// <summary>Converts a <see cref="double2"/> to two packed FP6 codes (x in low byte, y in high byte; bits 6–7 zero) with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact per element without intermediate float rounding; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double2_to_fp6x2")]
    public static ushort __nv_cvt_double2_to_fp6x2(double2 x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x.x, true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x.y, true, rounding));

    /// <summary>Converts a <see cref="double"/> to an FP6 code (bits 6–7 zero) with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact without intermediate float rounding; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double_to_fp6")]
    public static byte __nv_cvt_double_to_fp6(double x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x, true, rounding);

    /// <summary>Converts a <see cref="float2"/> to two packed FP6 codes (x in low byte, y in high byte; bits 6–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact per element; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float2_to_fp6x2")]
    public static ushort __nv_cvt_float2_to_fp6x2(float2 x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x.x, true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x.y, true, rounding));

    /// <summary>Converts a <see cref="float"/> to an FP6 code (bits 6–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float_to_fp6")]
    public static byte __nv_cvt_float_to_fp6(float x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x, true, rounding);

    /// <summary>Converts an FP6 code (top 2 bits ignored) to raw bfloat16.</summary>
    /// <remarks>
    /// <para>Result: exact for all 64 codes; invalid interpretation falls back to <c>__NV_E2M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp6_to_bf16raw")]
    public static __nv_bfloat16_raw __nv_cvt_fp6_to_bf16raw(byte x, __nv_fp6_interpretation_t fp6_interpretation) =>
        SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x));

    /// <summary>Converts an FP6 code (top 2 bits ignored) to raw binary16.</summary>
    /// <remarks>
    /// <para>Result: exact for all 64 codes; invalid interpretation falls back to <c>__NV_E2M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp6_to_halfraw")]
    public static __half_raw __nv_cvt_fp6_to_halfraw(byte x, __nv_fp6_interpretation_t fp6_interpretation) =>
        SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), x));

    /// <summary>Converts two packed FP6 codes (low byte x, high byte y; top 2 bits of each ignored) to raw bfloat16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element; invalid interpretation falls back to <c>__NV_E2M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp6x2_to_bf162raw")]
    public static __nv_bfloat162_raw __nv_cvt_fp6x2_to_bf162raw(ushort x, __nv_fp6_interpretation_t fp6_interpretation) => new()
    {
        x = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts two packed FP6 codes (low byte x, high byte y; top 2 bits of each ignored) to raw binary16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element; invalid interpretation falls back to <c>__NV_E2M3</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp6x2_to_halfraw2")]
    public static __half2_raw __nv_cvt_fp6x2_to_halfraw2(ushort x, __nv_fp6_interpretation_t fp6_interpretation) => new()
    {
        x = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.UnpackByte(x, 0))).x,
        y = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.UnpackByte(x, 1))).x,
    };

    /// <summary>Converts two raw binary16 values to two packed FP6 codes (x in low byte, y in high byte; bits 6–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact per element; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw2_to_fp6x2")]
    public static ushort __nv_cvt_halfraw2_to_fp6x2(__half2_raw x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.PackPair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.x }), true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.y }), true, rounding));

    /// <summary>Converts a raw binary16 value to an FP6 code (bits 6–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact; always saturates; NaN gives positive max; invalid interpretation falls back to <c>__NV_E2M3</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP6__MISC.html</c>; OCP MX v1.0 §5.3.2.</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw_to_fp6")]
    public static byte __nv_cvt_halfraw_to_fp6(__half_raw x, __nv_fp6_interpretation_t fp6_interpretation, cudaRoundMode rounding) =>
        SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.FromFp6(fp6_interpretation), SmallFloatEncoding.HalfRawToDouble(x), true, rounding);

    /// <summary>Converts two raw bfloat16 values to two packed FP4 codes (x in bits 0–3, y in bits 4–7).</summary>
    /// <remarks>
    /// <para>Result: exact per element; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw2_to_fp4x2")]
    public static byte __nv_cvt_bfloat16raw2_to_fp4x2(__nv_bfloat162_raw x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.PackFp4Pair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.x }), true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.BFloat16RawToDouble(new __nv_bfloat16_raw { x = x.y }), true, rounding));
    }

    /// <summary>Converts a raw bfloat16 value to an FP4 code (bits 4–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_bfloat16raw_to_fp4")]
    public static byte __nv_cvt_bfloat16raw_to_fp4(__nv_bfloat16_raw x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.BFloat16RawToDouble(x), true, rounding);
    }

    /// <summary>Converts a <see cref="double2"/> to two packed FP4 codes (x in bits 0–3, y in bits 4–7) with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact per element without intermediate float rounding; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double2_to_fp4x2")]
    public static byte __nv_cvt_double2_to_fp4x2(double2 x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.PackFp4Pair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, x.x, true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, x.y, true, rounding));
    }

    /// <summary>Converts a <see cref="double"/> to an FP4 code (bits 4–7 zero) with single rounding.</summary>
    /// <remarks>
    /// <para>Result: exact without intermediate float rounding; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_double_to_fp4")]
    public static byte __nv_cvt_double_to_fp4(double x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, x, true, rounding);
    }

    /// <summary>Converts a <see cref="float2"/> to two packed FP4 codes (x in bits 0–3, y in bits 4–7).</summary>
    /// <remarks>
    /// <para>Result: exact per element; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float2_to_fp4x2")]
    public static byte __nv_cvt_float2_to_fp4x2(float2 x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.PackFp4Pair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, x.x, true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, x.y, true, rounding));
    }

    /// <summary>Converts a <see cref="float"/> to an FP4 code (bits 4–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_float_to_fp4")]
    public static byte __nv_cvt_float_to_fp4(float x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, x, true, rounding);
    }

    /// <summary>Converts an FP4 code (top 4 bits ignored) to raw bfloat16.</summary>
    /// <remarks>
    /// <para>Result: exact for all 16 codes; invalid interpretation falls back to <c>__NV_E2M1</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp4_to_bf16raw")]
    public static __nv_bfloat16_raw __nv_cvt_fp4_to_bf16raw(byte x, __nv_fp4_interpretation_t fp4_interpretation)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, x));
    }

    /// <summary>Converts an FP4 code (top 4 bits ignored) to raw binary16.</summary>
    /// <remarks>
    /// <para>Result: exact for all 16 codes; invalid interpretation falls back to <c>__NV_E2M1</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp4_to_halfraw")]
    public static __half_raw __nv_cvt_fp4_to_halfraw(byte x, __nv_fp4_interpretation_t fp4_interpretation)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, x));
    }

    /// <summary>Converts two packed FP4 codes (bits 0–3 x, bits 4–7 y) to raw bfloat16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element; invalid interpretation falls back to <c>__NV_E2M1</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp4x2_to_bf162raw")]
    public static __nv_bfloat162_raw __nv_cvt_fp4x2_to_bf162raw(byte x, __nv_fp4_interpretation_t fp4_interpretation)
    {
        _ = fp4_interpretation;
        return new __nv_bfloat162_raw
        {
            x = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.UnpackNibble(x, 0))).x,
            y = SmallFloatEncoding.DoubleToBFloat16Raw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.UnpackNibble(x, 1))).x,
        };
    }

    /// <summary>Converts two packed FP4 codes (bits 0–3 x, bits 4–7 y) to raw binary16x2.</summary>
    /// <remarks>
    /// <para>Result: exact per element; invalid interpretation falls back to <c>__NV_E2M1</c>.</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("__nv_cvt_fp4x2_to_halfraw2")]
    public static __half2_raw __nv_cvt_fp4x2_to_halfraw2(byte x, __nv_fp4_interpretation_t fp4_interpretation)
    {
        _ = fp4_interpretation;
        return new __half2_raw
        {
            x = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.UnpackNibble(x, 0))).x,
            y = SmallFloatEncoding.DoubleToHalfRaw(SmallFloatEncoding.DecodeToDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.UnpackNibble(x, 1))).x,
        };
    }

    /// <summary>Converts two raw binary16 values to two packed FP4 codes (x in bits 0–3, y in bits 4–7).</summary>
    /// <remarks>
    /// <para>Result: exact per element; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw2_to_fp4x2")]
    public static byte __nv_cvt_halfraw2_to_fp4x2(__half2_raw x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.PackFp4Pair(
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.x }), true, rounding),
            SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.HalfRawToDouble(new __half_raw { x = x.y }), true, rounding));
    }

    /// <summary>Converts a raw binary16 value to an FP4 code (bits 4–7 zero).</summary>
    /// <remarks>
    /// <para>Result: exact; always saturates; NaN gives positive max (<c>0x07</c>); invalid interpretation falls back to <c>__NV_E2M1</c>; invalid rounding falls back to <c>cudaRoundNearest</c> (undocumented).</para>
    /// <para>Source: CUDA Math API 13.5, <c>group__CUDA__MATH__FP4__MISC.html</c>; OCP MX v1.0 §5.3.3.</para>
    /// </remarks>
    [CudaName("__nv_cvt_halfraw_to_fp4")]
    public static byte __nv_cvt_halfraw_to_fp4(__half_raw x, __nv_fp4_interpretation_t fp4_interpretation, cudaRoundMode rounding)
    {
        _ = fp4_interpretation;
        return SmallFloatEncoding.EncodeDouble(SmallFloatEncoding.E2M1, SmallFloatEncoding.HalfRawToDouble(x), true, rounding);
    }
}
