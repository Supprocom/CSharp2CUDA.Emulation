namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Converts a double to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first); NaN bit patterns are unspecified.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__double2bfloat16")]
    public static BFloat16 __double2bfloat16(double a) =>
        SmallFloatConversion.DoubleToBFloat16(a);

    /// <summary>Converts a float to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2bfloat16_rn")]
    public static BFloat16 __float2bfloat16_rn(float a) =>
        BFloat16.FromSingle(a);

    /// <summary>Converts a float to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2bfloat16_rz")]
    public static BFloat16 __float2bfloat16_rz(float a) =>
        SmallFloatConversion.DoubleToBFloat16(a, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a float to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2bfloat16_rd")]
    public static BFloat16 __float2bfloat16_rd(float a) =>
        SmallFloatConversion.DoubleToBFloat16(a, ExactRounding.Mode.Down);

    /// <summary>Converts a float to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2bfloat16_ru")]
    public static BFloat16 __float2bfloat16_ru(float a) =>
        SmallFloatConversion.DoubleToBFloat16(a, ExactRounding.Mode.Up);

    /// <summary>Converts a float to bfloat16 using round-to-nearest-even and replicates it into both lanes of a BFloat16x2.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float2bfloat162_rn")]
    public static BFloat16x2 __float2bfloat162_rn(float a)
    {
        var h = __float2bfloat16_rn(a);
        return new BFloat16x2(h, h);
    }

    /// <summary>Converts both lanes of a float2 to bfloat16 using round-to-nearest-even and packs them into a BFloat16x2.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__float22bfloat162_rn")]
    public static BFloat16x2 __float22bfloat162_rn(float2 a) =>
        new(__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y));

    /// <summary>Converts two floats to bfloat16 using round-to-nearest-even and packs them into a BFloat16x2.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__floats2bfloat162_rn")]
    public static BFloat16x2 __floats2bfloat162_rn(float a, float b) =>
        new(__float2bfloat16_rn(a), __float2bfloat16_rn(b));

    /// <summary>Converts both lanes of a BFloat16x2 to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat1622float2")]
    public static float2 __bfloat1622float2(BFloat16x2 a) =>
        new() { x = __bfloat162float(a.x), y = __bfloat162float(a.y) };

    /// <summary>Converts the low lane of a BFloat16x2 to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__low2float")]
    public static float __low2float(BFloat16x2 a) => __bfloat162float(a.x);

    /// <summary>Converts the high lane of a BFloat16x2 to float without loss.</summary>
    /// <remarks>
    /// <para>Result: exact; NaN bit patterns are unspecified. Denormals are kept on input and output (no CudaFloatFtz twin: PTX cvt.ftz applies only to .f32 inputs/results and CUDA Math API docs state no -ftz rule for named half/bfloat16 calls).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__high2float")]
    public static float __high2float(BFloat16x2 a) => __bfloat162float(a.y);

    /// <summary>Replicates a bfloat16 value into both lanes of a BFloat16x2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__bfloat162bfloat162")]
    public static BFloat16x2 __bfloat162bfloat162(BFloat16 a) => new(a, a);

    /// <summary>Packs two bfloat16 values into a BFloat16x2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__halves2bfloat162")]
    public static BFloat16x2 __halves2bfloat162(BFloat16 a, BFloat16 b) => new(a, b);

    /// <summary>Constructs a BFloat16x2 from its x and y components, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("make_bfloat162")]
    public static BFloat16x2 make_bfloat162(BFloat16 x, BFloat16 y) => new(x, y);

    /// <summary>Returns the low lane of a BFloat16x2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__low2bfloat16")]
    public static BFloat16 __low2bfloat16(BFloat16x2 a) => a.x;

    /// <summary>Returns the high lane of a BFloat16x2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__high2bfloat16")]
    public static BFloat16 __high2bfloat16(BFloat16x2 a) => a.y;

    /// <summary>Replicates the low lane of a BFloat16x2 into both lanes, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__low2bfloat162")]
    public static BFloat16x2 __low2bfloat162(BFloat16x2 a) => new(a.x, a.x);

    /// <summary>Replicates the high lane of a BFloat16x2 into both lanes, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__high2bfloat162")]
    public static BFloat16x2 __high2bfloat162(BFloat16x2 a) => new(a.y, a.y);

    /// <summary>Packs the low lanes of two BFloat16x2 values as (a.x, b.x), keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__lows2bfloat162")]
    public static BFloat16x2 __lows2bfloat162(BFloat16x2 a, BFloat16x2 b) => new(a.x, b.x);

    /// <summary>Packs the high lanes of two BFloat16x2 values as (a.y, b.y), keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__highs2bfloat162")]
    public static BFloat16x2 __highs2bfloat162(BFloat16x2 a, BFloat16x2 b) => new(a.y, b.y);

    /// <summary>Swaps the low and high lanes of a BFloat16x2, keeping all bits.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__lowhigh2highlow")]
    public static BFloat16x2 __lowhigh2highlow(BFloat16x2 a) => new(a.y, a.x);

    /// <summary>Reinterprets the 16 bits of a bfloat16 as a signed short without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__bfloat16_as_short")]
    public static short __bfloat16_as_short(BFloat16 h) => unchecked((short)h.Bits);

    /// <summary>Reinterprets the 16 bits of a bfloat16 as an unsigned short without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__bfloat16_as_ushort")]
    public static ushort __bfloat16_as_ushort(BFloat16 h) => h.Bits;

    /// <summary>Reinterprets the 16 bits of a signed short as a bfloat16 without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__short_as_bfloat16")]
    public static BFloat16 __short_as_bfloat16(short i) => new(unchecked((ushort)i));

    /// <summary>Reinterprets the 16 bits of an unsigned short as a bfloat16 without modification.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html.</para>
    /// </remarks>
    [CudaName("__ushort_as_bfloat16")]
    public static BFloat16 __ushort_as_bfloat16(ushort i) => new(i);

    /// <summary>Converts a bfloat16 to signed 8-bit integer, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162char_rz")]
    public static sbyte __bfloat162char_rz(BFloat16 h) => SmallFloatConversion.ToSByte(h.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Converts a bfloat16 to unsigned 8-bit integer, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162uchar_rz")]
    public static byte __bfloat162uchar_rz(BFloat16 h) => SmallFloatConversion.ToByte(h.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Converts a bfloat16 to short, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162short_rn")]
    public static short __bfloat162short_rn(BFloat16 h) => SmallFloatConversion.ToInt16(h.ToSingle(), ExactRounding.Mode.NearestEven);

    /// <summary>Converts a bfloat16 to short, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162short_rz")]
    public static short __bfloat162short_rz(BFloat16 h) => SmallFloatConversion.ToInt16(h.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Converts a bfloat16 to short, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162short_rd")]
    public static short __bfloat162short_rd(BFloat16 h) => SmallFloatConversion.ToInt16(h.ToSingle(), ExactRounding.Mode.Down);

    /// <summary>Converts a bfloat16 to short, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162short_ru")]
    public static short __bfloat162short_ru(BFloat16 h) => SmallFloatConversion.ToInt16(h.ToSingle(), ExactRounding.Mode.Up);

    /// <summary>Converts a bfloat16 to unsigned short, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ushort_rn")]
    public static ushort __bfloat162ushort_rn(BFloat16 h) => SmallFloatConversion.ToUInt16(h.ToSingle(), ExactRounding.Mode.NearestEven);

    /// <summary>Converts a bfloat16 to unsigned short, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ushort_rz")]
    public static ushort __bfloat162ushort_rz(BFloat16 h) => SmallFloatConversion.ToUInt16(h.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Converts a bfloat16 to unsigned short, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ushort_rd")]
    public static ushort __bfloat162ushort_rd(BFloat16 h) => SmallFloatConversion.ToUInt16(h.ToSingle(), ExactRounding.Mode.Down);

    /// <summary>Converts a bfloat16 to unsigned short, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ushort_ru")]
    public static ushort __bfloat162ushort_ru(BFloat16 h) => SmallFloatConversion.ToUInt16(h.ToSingle(), ExactRounding.Mode.Up);

    /// <summary>Converts a bfloat16 to int, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162int_rn")]
    public static int __bfloat162int_rn(BFloat16 h) => SmallFloatConversion.ToInt32(h.ToSingle(), ExactRounding.Mode.NearestEven);

    /// <summary>Converts a bfloat16 to int, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162int_rz")]
    public static int __bfloat162int_rz(BFloat16 h) => SmallFloatConversion.ToInt32(h.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Converts a bfloat16 to int, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162int_rd")]
    public static int __bfloat162int_rd(BFloat16 h) => SmallFloatConversion.ToInt32(h.ToSingle(), ExactRounding.Mode.Down);

    /// <summary>Converts a bfloat16 to int, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162int_ru")]
    public static int __bfloat162int_ru(BFloat16 h) => SmallFloatConversion.ToInt32(h.ToSingle(), ExactRounding.Mode.Up);

    /// <summary>Converts a bfloat16 to unsigned int, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162uint_rn")]
    public static uint __bfloat162uint_rn(BFloat16 h) => SmallFloatConversion.ToUInt32(h.ToSingle(), ExactRounding.Mode.NearestEven);

    /// <summary>Converts a bfloat16 to unsigned int, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162uint_rz")]
    public static uint __bfloat162uint_rz(BFloat16 h) => SmallFloatConversion.ToUInt32(h.ToSingle(), ExactRounding.Mode.TowardZero);

    /// <summary>Converts a bfloat16 to unsigned int, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162uint_rd")]
    public static uint __bfloat162uint_rd(BFloat16 h) => SmallFloatConversion.ToUInt32(h.ToSingle(), ExactRounding.Mode.Down);

    /// <summary>Converts a bfloat16 to unsigned int, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162uint_ru")]
    public static uint __bfloat162uint_ru(BFloat16 h) => SmallFloatConversion.ToUInt32(h.ToSingle(), ExactRounding.Mode.Up);

    /// <summary>Converts a bfloat16 to long long, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ll_rn")]
    public static long __bfloat162ll_rn(BFloat16 h) => __double2ll_rn(h.ToSingle());

    /// <summary>Converts a bfloat16 to long long, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ll_rz")]
    public static long __bfloat162ll_rz(BFloat16 h) => __double2ll_rz(h.ToSingle());

    /// <summary>Converts a bfloat16 to long long, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ll_rd")]
    public static long __bfloat162ll_rd(BFloat16 h) => __double2ll_rd(h.ToSingle());

    /// <summary>Converts a bfloat16 to long long, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives <see cref="long.MinValue"/> (0x8000000000000000).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ll_ru")]
    public static long __bfloat162ll_ru(BFloat16 h) => __double2ll_ru(h.ToSingle());

    /// <summary>Converts a bfloat16 to unsigned long long, rounding to nearest even and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ull_rn")]
    public static ulong __bfloat162ull_rn(BFloat16 h) => __double2ull_rn(h.ToSingle());

    /// <summary>Converts a bfloat16 to unsigned long long, rounding toward zero and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ull_rz")]
    public static ulong __bfloat162ull_rz(BFloat16 h) => __double2ull_rz(h.ToSingle());

    /// <summary>Converts a bfloat16 to unsigned long long, rounding toward negative infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ull_rd")]
    public static ulong __bfloat162ull_rd(BFloat16 h) => __double2ull_rd(h.ToSingle());

    /// <summary>Converts a bfloat16 to unsigned long long, rounding toward positive infinity and saturating.</summary>
    /// <remarks>
    /// <para>Result: exact; out-of-range values and infinities saturate to the destination range, and NaN gives 0x8000000000000000.</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__bfloat162ull_ru")]
    public static ulong __bfloat162ull_ru(BFloat16 h) => __double2ull_ru(h.ToSingle());

    /// <summary>Converts a short to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2bfloat16_rn")]
    public static BFloat16 __short2bfloat16_rn(short i) => SmallFloatConversion.Int64ToBFloat16(i);

    /// <summary>Converts a short to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2bfloat16_rz")]
    public static BFloat16 __short2bfloat16_rz(short i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a short to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2bfloat16_rd")]
    public static BFloat16 __short2bfloat16_rd(short i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.Down);

    /// <summary>Converts a short to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__short2bfloat16_ru")]
    public static BFloat16 __short2bfloat16_ru(short i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned short to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2bfloat16_rn")]
    public static BFloat16 __ushort2bfloat16_rn(ushort i) => SmallFloatConversion.UInt64ToBFloat16(i);

    /// <summary>Converts an unsigned short to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2bfloat16_rz")]
    public static BFloat16 __ushort2bfloat16_rz(ushort i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned short to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2bfloat16_rd")]
    public static BFloat16 __ushort2bfloat16_rd(ushort i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned short to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ushort2bfloat16_ru")]
    public static BFloat16 __ushort2bfloat16_ru(ushort i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.Up);

    /// <summary>Converts an int to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2bfloat16_rn")]
    public static BFloat16 __int2bfloat16_rn(int i) => SmallFloatConversion.Int64ToBFloat16(i);

    /// <summary>Converts an int to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2bfloat16_rz")]
    public static BFloat16 __int2bfloat16_rz(int i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an int to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2bfloat16_rd")]
    public static BFloat16 __int2bfloat16_rd(int i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.Down);

    /// <summary>Converts an int to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__int2bfloat16_ru")]
    public static BFloat16 __int2bfloat16_ru(int i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned int to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2bfloat16_rn")]
    public static BFloat16 __uint2bfloat16_rn(uint i) => SmallFloatConversion.UInt64ToBFloat16(i);

    /// <summary>Converts an unsigned int to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2bfloat16_rz")]
    public static BFloat16 __uint2bfloat16_rz(uint i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned int to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2bfloat16_rd")]
    public static BFloat16 __uint2bfloat16_rd(uint i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned int to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__uint2bfloat16_ru")]
    public static BFloat16 __uint2bfloat16_ru(uint i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.Up);

    /// <summary>Converts a long long to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2bfloat16_rn")]
    public static BFloat16 __ll2bfloat16_rn(long i) => SmallFloatConversion.Int64ToBFloat16(i);

    /// <summary>Converts a long long to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2bfloat16_rz")]
    public static BFloat16 __ll2bfloat16_rz(long i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a long long to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2bfloat16_rd")]
    public static BFloat16 __ll2bfloat16_rd(long i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.Down);

    /// <summary>Converts a long long to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ll2bfloat16_ru")]
    public static BFloat16 __ll2bfloat16_ru(long i) => SmallFloatConversion.Int64ToBFloat16(i, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned long long to bfloat16 with one rounding to nearest, ties to even.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2bfloat16_rn")]
    public static BFloat16 __ull2bfloat16_rn(ulong i) => SmallFloatConversion.UInt64ToBFloat16(i);

    /// <summary>Converts an unsigned long long to bfloat16 with one rounding toward zero.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2bfloat16_rz")]
    public static BFloat16 __ull2bfloat16_rz(ulong i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned long long to bfloat16 with one rounding toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2bfloat16_rd")]
    public static BFloat16 __ull2bfloat16_rd(ulong i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned long long to bfloat16 with one rounding toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: correctly rounded (never rounded through float first).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, cvt.</para>
    /// </remarks>
    [CudaName("__ull2bfloat16_ru")]
    public static BFloat16 __ull2bfloat16_ru(ulong i) => SmallFloatConversion.UInt64ToBFloat16(i, ExactRounding.Mode.Up);
}
