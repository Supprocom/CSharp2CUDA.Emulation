namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Converts a double to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first); NaN bit patterns are unspecified.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__double2half")]
    public static Half __double2half(double a) =>
        SmallFloatConversion.DoubleToHalf(a, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a float to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2half")]
    public static Half __float2half(float a) =>
        SmallFloatConversion.DoubleToHalf(a, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a float to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2half_rn")]
    public static Half __float2half_rn(float a) =>
        SmallFloatConversion.DoubleToHalf(a, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a float to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2half_rz")]
    public static Half __float2half_rz(float a) =>
        SmallFloatConversion.DoubleToHalf(a, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a float to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2half_rd")]
    public static Half __float2half_rd(float a) =>
        SmallFloatConversion.DoubleToHalf(a, ExactRounding.Mode.Down);

    /// <summary>Converts a float to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2half_ru")]
    public static Half __float2half_ru(float a) =>
        SmallFloatConversion.DoubleToHalf(a, ExactRounding.Mode.Up);

    /// <summary>Converts a float to half using round-to-nearest-even and replicates it into both lanes of a Half2.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2half2_rn")]
    public static Half2 __float2half2_rn(float a)
    {
        var h = __float2half_rn(a);
        return new Half2(h, h);
    }

    /// <summary>Converts both lanes of a float2 to half using round-to-nearest-even and packs them into a Half2.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float22half2_rn")]
    public static Half2 __float22half2_rn(float2 a) =>
        new(__float2half_rn(a.x), __float2half_rn(a.y));

    /// <summary>Converts two floats to half using round-to-nearest-even and packs them into a Half2.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__floats2half2_rn")]
    public static Half2 __floats2half2_rn(float a, float b) =>
        new(__float2half_rn(a), __float2half_rn(b));

    /// <summary>Converts a half value to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2float")]
    public static float __half2float(Half a) => (float)a;

    /// <summary>Converts both lanes of a Half2 to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half22float2")]
    public static float2 __half22float2(Half2 a) =>
        new() { x = __half2float(a.x), y = __half2float(a.y) };

    /// <summary>Converts the low lane of a Half2 to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__low2float")]
    public static float __low2float(Half2 a) => __half2float(a.x);

    /// <summary>Converts the high lane of a Half2 to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__high2float")]
    public static float __high2float(Half2 a) => __half2float(a.y);

    /// <summary>Replicates a half value into both lanes of a Half2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__half2half2")]
    public static Half2 __half2half2(Half a) => new(a, a);

    /// <summary>Packs two half values into a Half2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__halves2half2")]
    public static Half2 __halves2half2(Half a, Half b) => new(a, b);

    /// <summary>Constructs a Half2 from its x and y components, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("make_half2")]
    public static Half2 make_half2(Half x, Half y) => new(x, y);

    /// <summary>Returns the low lane of a Half2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__low2half")]
    public static Half __low2half(Half2 a) => a.x;

    /// <summary>Returns the high lane of a Half2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__high2half")]
    public static Half __high2half(Half2 a) => a.y;

    /// <summary>Replicates the low lane of a Half2 into both lanes, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__low2half2")]
    public static Half2 __low2half2(Half2 a) => new(a.x, a.x);

    /// <summary>Replicates the high lane of a Half2 into both lanes, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__high2half2")]
    public static Half2 __high2half2(Half2 a) => new(a.y, a.y);

    /// <summary>Packs the low lanes of two Half2 values as (a.x, b.x), keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__lows2half2")]
    public static Half2 __lows2half2(Half2 a, Half2 b) => new(a.x, b.x);

    /// <summary>Packs the high lanes of two Half2 values as (a.y, b.y), keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__highs2half2")]
    public static Half2 __highs2half2(Half2 a, Half2 b) => new(a.y, b.y);

    /// <summary>Swaps the low and high lanes of a Half2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__lowhigh2highlow")]
    public static Half2 __lowhigh2highlow(Half2 a) => new(a.y, a.x);

    /// <summary>Reinterprets the 16 bits of a half as a signed short without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__half_as_short")]
    public static short __half_as_short(Half h) => unchecked((short)BitConverter.HalfToUInt16Bits(h));

    /// <summary>Reinterprets the 16 bits of a half as an unsigned short without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__half_as_ushort")]
    public static ushort __half_as_ushort(Half h) => BitConverter.HalfToUInt16Bits(h);

    /// <summary>Reinterprets the 16 bits of a signed short as a half without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__short_as_half")]
    public static Half __short_as_half(short i) => BitConverter.UInt16BitsToHalf(unchecked((ushort)i));

    /// <summary>Reinterprets the 16 bits of an unsigned short as a half without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html.</para>
    /// </remarks>
    [CudaName("__ushort_as_half")]
    public static Half __ushort_as_half(ushort i) => BitConverter.UInt16BitsToHalf(i);

    /// <summary>Converts a half to signed 8-bit integer, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2char_rz")]
    public static sbyte __half2char_rz(Half h) => SmallFloatConversion.ToSByte((double)h, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a half to unsigned 8-bit integer, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2uchar_rz")]
    public static byte __half2uchar_rz(Half h) => SmallFloatConversion.ToByte((double)h, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a half to short, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2short_rn")]
    public static short __half2short_rn(Half h) => SmallFloatConversion.ToInt16((double)h, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a half to short, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2short_rz")]
    public static short __half2short_rz(Half h) => SmallFloatConversion.ToInt16((double)h, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a half to short, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2short_rd")]
    public static short __half2short_rd(Half h) => SmallFloatConversion.ToInt16((double)h, ExactRounding.Mode.Down);

    /// <summary>Converts a half to short, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2short_ru")]
    public static short __half2short_ru(Half h) => SmallFloatConversion.ToInt16((double)h, ExactRounding.Mode.Up);

    /// <summary>Converts a half to unsigned short, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ushort_rn")]
    public static ushort __half2ushort_rn(Half h) => SmallFloatConversion.ToUInt16((double)h, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a half to unsigned short, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ushort_rz")]
    public static ushort __half2ushort_rz(Half h) => SmallFloatConversion.ToUInt16((double)h, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a half to unsigned short, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ushort_rd")]
    public static ushort __half2ushort_rd(Half h) => SmallFloatConversion.ToUInt16((double)h, ExactRounding.Mode.Down);

    /// <summary>Converts a half to unsigned short, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ushort_ru")]
    public static ushort __half2ushort_ru(Half h) => SmallFloatConversion.ToUInt16((double)h, ExactRounding.Mode.Up);

    /// <summary>Converts a half to int, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2int_rn")]
    public static int __half2int_rn(Half h) => SmallFloatConversion.ToInt32((double)h, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a half to int, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2int_rz")]
    public static int __half2int_rz(Half h) => SmallFloatConversion.ToInt32((double)h, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a half to int, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2int_rd")]
    public static int __half2int_rd(Half h) => SmallFloatConversion.ToInt32((double)h, ExactRounding.Mode.Down);

    /// <summary>Converts a half to int, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2int_ru")]
    public static int __half2int_ru(Half h) => SmallFloatConversion.ToInt32((double)h, ExactRounding.Mode.Up);

    /// <summary>Converts a half to unsigned int, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2uint_rn")]
    public static uint __half2uint_rn(Half h) => SmallFloatConversion.ToUInt32((double)h, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a half to unsigned int, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2uint_rz")]
    public static uint __half2uint_rz(Half h) => SmallFloatConversion.ToUInt32((double)h, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a half to unsigned int, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2uint_rd")]
    public static uint __half2uint_rd(Half h) => SmallFloatConversion.ToUInt32((double)h, ExactRounding.Mode.Down);

    /// <summary>Converts a half to unsigned int, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2uint_ru")]
    public static uint __half2uint_ru(Half h) => SmallFloatConversion.ToUInt32((double)h, ExactRounding.Mode.Up);

    /// <summary>Converts a half to long long, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ll_rn")]
    public static long __half2ll_rn(Half h) => __double2ll_rn((double)h);

    /// <summary>Converts a half to long long, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ll_rz")]
    public static long __half2ll_rz(Half h) => __double2ll_rz((double)h);

    /// <summary>Converts a half to long long, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ll_rd")]
    public static long __half2ll_rd(Half h) => __double2ll_rd((double)h);

    /// <summary>Converts a half to long long, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ll_ru")]
    public static long __half2ll_ru(Half h) => __double2ll_ru((double)h);

    /// <summary>Converts a half to unsigned long long, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ull_rn")]
    public static ulong __half2ull_rn(Half h) => __double2ull_rn((double)h);

    /// <summary>Converts a half to unsigned long long, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ull_rz")]
    public static ulong __half2ull_rz(Half h) => __double2ull_rz((double)h);

    /// <summary>Converts a half to unsigned long long, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ull_rd")]
    public static ulong __half2ull_rd(Half h) => __double2ull_rd((double)h);

    /// <summary>Converts a half to unsigned long long, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__half2ull_ru")]
    public static ulong __half2ull_ru(Half h) => __double2ull_ru((double)h);

    /// <summary>Converts a short to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2half_rn")]
    public static Half __short2half_rn(short i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a short to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2half_rz")]
    public static Half __short2half_rz(short i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a short to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2half_rd")]
    public static Half __short2half_rd(short i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.Down);

    /// <summary>Converts a short to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2half_ru")]
    public static Half __short2half_ru(short i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned short to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2half_rn")]
    public static Half __ushort2half_rn(ushort i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an unsigned short to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2half_rz")]
    public static Half __ushort2half_rz(ushort i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned short to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2half_rd")]
    public static Half __ushort2half_rd(ushort i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned short to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2half_ru")]
    public static Half __ushort2half_ru(ushort i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.Up);

    /// <summary>Converts an int to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2half_rn")]
    public static Half __int2half_rn(int i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an int to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2half_rz")]
    public static Half __int2half_rz(int i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an int to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2half_rd")]
    public static Half __int2half_rd(int i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.Down);

    /// <summary>Converts an int to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2half_ru")]
    public static Half __int2half_ru(int i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned int to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2half_rn")]
    public static Half __uint2half_rn(uint i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an unsigned int to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2half_rz")]
    public static Half __uint2half_rz(uint i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned int to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2half_rd")]
    public static Half __uint2half_rd(uint i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned int to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2half_ru")]
    public static Half __uint2half_ru(uint i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.Up);

    /// <summary>Converts a long long to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2half_rn")]
    public static Half __ll2half_rn(long i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a long long to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2half_rz")]
    public static Half __ll2half_rz(long i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a long long to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2half_rd")]
    public static Half __ll2half_rd(long i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.Down);

    /// <summary>Converts a long long to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2half_ru")]
    public static Half __ll2half_ru(long i) => SmallFloatConversion.Int64ToHalf(i, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned long long to half with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2half_rn")]
    public static Half __ull2half_rn(ulong i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an unsigned long long to half with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2half_rz")]
    public static Half __ull2half_rz(ulong i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned long long to half with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2half_rd")]
    public static Half __ull2half_rd(ulong i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned long long to half with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2half_ru")]
    public static Half __ull2half_ru(ulong i) => SmallFloatConversion.UInt64ToHalf(i, ExactRounding.Mode.Up);
}
