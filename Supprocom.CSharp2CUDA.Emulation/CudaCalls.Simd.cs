namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    private const int BitsPerByte = 8;
    private const int HalfBits = sizeof(short) * BitsPerByte;

    /// <summary>Computes the unsigned 16-bit absolute value of each signed 16-bit halfword.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabs2")]
    public static uint __vabs2(uint a) =>
        MapSigned2(a, static x => Math.Abs(x));

    /// <summary>Computes the unsigned 8-bit absolute value of each signed 8-bit byte.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabs4")]
    public static uint __vabs4(uint a) =>
        MapSigned4(a, static x => Math.Abs(x));

    /// <summary>Computes the signed-saturating absolute value of each signed 16-bit halfword.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabsss2")]
    public static uint __vabsss2(uint a) =>
        MapSigned2(a, static x => SatSigned2(Math.Abs(x)));

    /// <summary>Computes the signed-saturating absolute value of each signed 8-bit byte.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabsss4")]
    public static uint __vabsss4(uint a) =>
        MapSigned4(a, static x => SatSigned4(Math.Abs(x)));

    /// <summary>Negates each 16-bit halfword with wrap-around.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vneg2")]
    public static uint __vneg2(uint a) =>
        MapSigned2(a, static x => -x);

    /// <summary>Negates each 8-bit byte with wrap-around.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vneg4")]
    public static uint __vneg4(uint a) =>
        MapSigned4(a, static x => -x);

    /// <summary>Negates each signed 16-bit halfword with signed saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vnegss2")]
    public static uint __vnegss2(uint a) =>
        MapSigned2(a, static x => SatSigned2(-x));

    /// <summary>Negates each signed 8-bit byte with signed saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vnegss4")]
    public static uint __vnegss4(uint a) =>
        MapSigned4(a, static x => SatSigned4(-x));

    /// <summary>Computes the unsigned 16-bit absolute difference of each pair of signed 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabsdiffs2")]
    public static uint __vabsdiffs2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the unsigned 8-bit absolute difference of each pair of signed 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabsdiffs4")]
    public static uint __vabsdiffs4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the unsigned 16-bit absolute difference of each pair of unsigned 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabsdiffu2")]
    public static uint __vabsdiffu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the unsigned 8-bit absolute difference of each pair of unsigned 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vabsdiffu4")]
    public static uint __vabsdiffu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the sum of the absolute differences of the two pairs of signed 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsads2")]
    public static uint __vsads2(uint a, uint b) =>
        SumSigned2(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the sum of the absolute differences of the four pairs of signed 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsads4")]
    public static uint __vsads4(uint a, uint b) =>
        SumSigned4(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the sum of the absolute differences of the two pairs of unsigned 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsadu2")]
    public static uint __vsadu2(uint a, uint b) =>
        SumUnsigned2(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Computes the sum of the absolute differences of the four pairs of unsigned 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsadu4")]
    public static uint __vsadu4(uint a, uint b) =>
        SumUnsigned4(a, b, static (x, y) => Math.Abs(x - y));

    /// <summary>Adds each pair of 16-bit halfwords with wrap-around.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vadd2")]
    public static uint __vadd2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => x + y);

    /// <summary>Adds each pair of 8-bit bytes with wrap-around.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vadd4")]
    public static uint __vadd4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => x + y);

    /// <summary>Adds each pair of signed 16-bit halfwords with signed saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vaddss2")]
    public static uint __vaddss2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => SatSigned2(x + y));

    /// <summary>Adds each pair of signed 8-bit bytes with signed saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vaddss4")]
    public static uint __vaddss4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => SatSigned4(x + y));

    /// <summary>Adds each pair of unsigned 16-bit halfwords with unsigned saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vaddus2")]
    public static uint __vaddus2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => SatUnsigned2(x + y));

    /// <summary>Adds each pair of unsigned 8-bit bytes with unsigned saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vaddus4")]
    public static uint __vaddus4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => SatUnsigned4(x + y));

    /// <summary>Subtracts each pair of 16-bit halfwords with wrap-around.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsub2")]
    public static uint __vsub2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => x - y);

    /// <summary>Subtracts each pair of 8-bit bytes with wrap-around.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsub4")]
    public static uint __vsub4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => x - y);

    /// <summary>Subtracts each pair of signed 16-bit halfwords with signed saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsubss2")]
    public static uint __vsubss2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => SatSigned2(x - y));

    /// <summary>Subtracts each pair of signed 8-bit bytes with signed saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsubss4")]
    public static uint __vsubss4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => SatSigned4(x - y));

    /// <summary>Subtracts each pair of unsigned 16-bit halfwords with unsigned saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsubus2")]
    public static uint __vsubus2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => SatUnsigned2(x - y));

    /// <summary>Subtracts each pair of unsigned 8-bit bytes with unsigned saturation.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsubus4")]
    public static uint __vsubus4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => SatUnsigned4(x - y));

    /// <summary>Computes the average of each pair of signed 16-bit halfwords with ties rounded away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; PTX ISA, vavrg2.
    /// </remarks>
    [CudaName("__vavgs2")]
    public static uint __vavgs2(uint a, uint b) =>
        MapSigned2(a, b, AverageSigned);

    /// <summary>Computes the average of each pair of signed 8-bit bytes with ties rounded away from zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; PTX ISA, vavrg4.
    /// </remarks>
    [CudaName("__vavgs4")]
    public static uint __vavgs4(uint a, uint b) =>
        MapSigned4(a, b, AverageSigned);

    /// <summary>Computes the average of each pair of unsigned 16-bit halfwords with ties rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vavgu2")]
    public static uint __vavgu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => (x + y + 1) >> 1);

    /// <summary>Computes the average of each pair of unsigned 8-bit bytes with ties rounded up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vavgu4")]
    public static uint __vavgu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => (x + y + 1) >> 1);

    /// <summary>Computes the average of each pair of unsigned 16-bit halfwords with ties rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vhaddu2")]
    public static uint __vhaddu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => (x + y) >> 1);

    /// <summary>Computes the average of each pair of unsigned 8-bit bytes with ties rounded toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vhaddu4")]
    public static uint __vhaddu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => (x + y) >> 1);

    /// <summary>Computes the maximum of each pair of signed 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vmaxs2")]
    public static uint __vmaxs2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Math.Max(x, y));

    /// <summary>Computes the maximum of each pair of signed 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vmaxs4")]
    public static uint __vmaxs4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Math.Max(x, y));

    /// <summary>Computes the maximum of each pair of unsigned 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vmaxu2")]
    public static uint __vmaxu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Math.Max(x, y));

    /// <summary>Computes the maximum of each pair of unsigned 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vmaxu4")]
    public static uint __vmaxu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Math.Max(x, y));

    /// <summary>Computes the minimum of each pair of signed 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vmins2")]
    public static uint __vmins2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Math.Min(x, y));

    /// <summary>Computes the minimum of each pair of signed 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vmins4")]
    public static uint __vmins4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Math.Min(x, y));

    /// <summary>Computes the minimum of each pair of unsigned 16-bit halfwords.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vminu2")]
    public static uint __vminu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Math.Min(x, y));

    /// <summary>Computes the minimum of each pair of unsigned 8-bit bytes.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vminu4")]
    public static uint __vminu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Math.Min(x, y));

    /// <summary>Compares each pair of 16-bit halfwords for equality, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpeq2")]
    public static uint __vcmpeq2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Mask2(x == y));

    /// <summary>Compares each pair of 8-bit bytes for equality, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpeq4")]
    public static uint __vcmpeq4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Mask4(x == y));

    /// <summary>Compares each pair of 16-bit halfwords for inequality, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpne2")]
    public static uint __vcmpne2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Mask2(x != y));

    /// <summary>Compares each pair of 8-bit bytes for inequality, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpne4")]
    public static uint __vcmpne4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Mask4(x != y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &gt;= b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpges2")]
    public static uint __vcmpges2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Mask2(x >= y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &gt;= b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpges4")]
    public static uint __vcmpges4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Mask4(x >= y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &gt;= b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpgeu2")]
    public static uint __vcmpgeu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Mask2(x >= y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &gt;= b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpgeu4")]
    public static uint __vcmpgeu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Mask4(x >= y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &gt; b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpgts2")]
    public static uint __vcmpgts2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Mask2(x > y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &gt; b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpgts4")]
    public static uint __vcmpgts4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Mask4(x > y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &gt; b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpgtu2")]
    public static uint __vcmpgtu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Mask2(x > y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &gt; b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpgtu4")]
    public static uint __vcmpgtu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Mask4(x > y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &lt;= b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmples2")]
    public static uint __vcmples2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Mask2(x <= y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &lt;= b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmples4")]
    public static uint __vcmples4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Mask4(x <= y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &lt;= b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpleu2")]
    public static uint __vcmpleu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Mask2(x <= y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &lt;= b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpleu4")]
    public static uint __vcmpleu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Mask4(x <= y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &lt; b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmplts2")]
    public static uint __vcmplts2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Mask2(x < y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &lt; b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmplts4")]
    public static uint __vcmplts4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Mask4(x < y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &lt; b, returning 0xFFFF or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpltu2")]
    public static uint __vcmpltu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Mask2(x < y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &lt; b, returning 0xFF or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vcmpltu4")]
    public static uint __vcmpltu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Mask4(x < y));

    /// <summary>Compares each pair of 16-bit halfwords for equality, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vseteq2")]
    public static uint __vseteq2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Flag(x == y));

    /// <summary>Compares each pair of 8-bit bytes for equality, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vseteq4")]
    public static uint __vseteq4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Flag(x == y));

    /// <summary>Compares each pair of 16-bit halfwords for inequality, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetne2")]
    public static uint __vsetne2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Flag(x != y));

    /// <summary>Compares each pair of 8-bit bytes for inequality, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetne4")]
    public static uint __vsetne4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Flag(x != y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &gt;= b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetges2")]
    public static uint __vsetges2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Flag(x >= y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &gt;= b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetges4")]
    public static uint __vsetges4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Flag(x >= y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &gt;= b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetgeu2")]
    public static uint __vsetgeu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Flag(x >= y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &gt;= b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetgeu4")]
    public static uint __vsetgeu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Flag(x >= y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &gt; b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetgts2")]
    public static uint __vsetgts2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Flag(x > y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &gt; b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetgts4")]
    public static uint __vsetgts4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Flag(x > y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &gt; b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetgtu2")]
    public static uint __vsetgtu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Flag(x > y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &gt; b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetgtu4")]
    public static uint __vsetgtu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Flag(x > y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &lt;= b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetles2")]
    public static uint __vsetles2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Flag(x <= y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &lt;= b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetles4")]
    public static uint __vsetles4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Flag(x <= y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &lt;= b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetleu2")]
    public static uint __vsetleu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Flag(x <= y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &lt;= b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetleu4")]
    public static uint __vsetleu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Flag(x <= y));

    /// <summary>Compares each pair of signed 16-bit halfwords for a &lt; b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetlts2")]
    public static uint __vsetlts2(uint a, uint b) =>
        MapSigned2(a, b, static (x, y) => Flag(x < y));

    /// <summary>Compares each pair of signed 8-bit bytes for a &lt; b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetlts4")]
    public static uint __vsetlts4(uint a, uint b) =>
        MapSigned4(a, b, static (x, y) => Flag(x < y));

    /// <summary>Compares each pair of unsigned 16-bit halfwords for a &lt; b, returning 0x0001 or 0x0000 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetltu2")]
    public static uint __vsetltu2(uint a, uint b) =>
        MapUnsigned2(a, b, static (x, y) => Flag(x < y));

    /// <summary>Compares each pair of unsigned 8-bit bytes for a &lt; b, returning 0x01 or 0x00 per lane.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics.
    /// </remarks>
    [CudaName("__vsetltu4")]
    public static uint __vsetltu4(uint a, uint b) =>
        MapUnsigned4(a, b, static (x, y) => Flag(x < y));

    private static uint Combine2(int lo, int hi) =>
        (ushort)lo | ((uint)hi << HalfBits);

    private static uint Combine4(int b0, int b1, int b2, int b3) =>
        (byte)b0
        | ((uint)(byte)b1 << BitsPerByte)
        | ((uint)(byte)b2 << (2 * BitsPerByte))
        | ((uint)b3 << (3 * BitsPerByte));

    private static uint MapSigned2(uint a, Func<int, int> op) =>
        Combine2(op((short)a), op((short)(a >> HalfBits)));

    private static uint MapSigned4(uint a, Func<int, int> op) =>
        Combine4(
            op((sbyte)a),
            op((sbyte)(a >> BitsPerByte)),
            op((sbyte)(a >> (2 * BitsPerByte))),
            op((sbyte)(a >> (3 * BitsPerByte))));

    private static uint MapSigned2(uint a, uint b, Func<int, int, int> op) =>
        Combine2(
            op((short)a, (short)b),
            op((short)(a >> HalfBits), (short)(b >> HalfBits)));

    private static uint MapSigned4(uint a, uint b, Func<int, int, int> op) =>
        Combine4(
            op((sbyte)a, (sbyte)b),
            op((sbyte)(a >> BitsPerByte), (sbyte)(b >> BitsPerByte)),
            op((sbyte)(a >> (2 * BitsPerByte)), (sbyte)(b >> (2 * BitsPerByte))),
            op((sbyte)(a >> (3 * BitsPerByte)), (sbyte)(b >> (3 * BitsPerByte))));

    private static uint MapUnsigned2(uint a, uint b, Func<int, int, int> op) =>
        Combine2(
            op((ushort)a, (ushort)b),
            op((ushort)(a >> HalfBits), (ushort)(b >> HalfBits)));

    private static uint MapUnsigned4(uint a, uint b, Func<int, int, int> op) =>
        Combine4(
            op((byte)a, (byte)b),
            op((byte)(a >> BitsPerByte), (byte)(b >> BitsPerByte)),
            op((byte)(a >> (2 * BitsPerByte)), (byte)(b >> (2 * BitsPerByte))),
            op((byte)(a >> (3 * BitsPerByte)), (byte)(b >> (3 * BitsPerByte))));

    private static uint SumSigned2(uint a, uint b, Func<int, int, int> op) =>
        (uint)(op((short)a, (short)b)
            + op((short)(a >> HalfBits), (short)(b >> HalfBits)));

    private static uint SumSigned4(uint a, uint b, Func<int, int, int> op) =>
        (uint)(op((sbyte)a, (sbyte)b)
            + op((sbyte)(a >> BitsPerByte), (sbyte)(b >> BitsPerByte))
            + op((sbyte)(a >> (2 * BitsPerByte)), (sbyte)(b >> (2 * BitsPerByte)))
            + op((sbyte)(a >> (3 * BitsPerByte)), (sbyte)(b >> (3 * BitsPerByte))));

    private static uint SumUnsigned2(uint a, uint b, Func<int, int, int> op) =>
        (uint)(op((ushort)a, (ushort)b)
            + op((ushort)(a >> HalfBits), (ushort)(b >> HalfBits)));

    private static uint SumUnsigned4(uint a, uint b, Func<int, int, int> op) =>
        (uint)(op((byte)a, (byte)b)
            + op((byte)(a >> BitsPerByte), (byte)(b >> BitsPerByte))
            + op((byte)(a >> (2 * BitsPerByte)), (byte)(b >> (2 * BitsPerByte)))
            + op((byte)(a >> (3 * BitsPerByte)), (byte)(b >> (3 * BitsPerByte))));

    private static int SatSigned2(int value) =>
        Math.Clamp(value, short.MinValue, short.MaxValue);

    private static int SatSigned4(int value) =>
        Math.Clamp(value, sbyte.MinValue, sbyte.MaxValue);

    private static int SatUnsigned2(int value) =>
        Math.Clamp(value, 0, ushort.MaxValue);

    private static int SatUnsigned4(int value) =>
        Math.Clamp(value, 0, byte.MaxValue);

    private static int AverageSigned(int x, int y)
    {
        var sum = x + y;
        return sum >= 0 ? (sum + 1) >> 1 : sum >> 1;
    }

    private static int Mask2(bool condition) => condition ? ushort.MaxValue : 0;

    private static int Mask4(bool condition) => condition ? byte.MaxValue : 0;

    private static int Flag(bool condition) => condition ? 1 : 0;
}
