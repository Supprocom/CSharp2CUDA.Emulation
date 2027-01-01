namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const ushort
        HalfNegInfBits = 0xFC00,
        BFloat16NegInfBits = 0xFF80;

    private const uint
        MaskTrue = 0x0000FFFFu;

    private const int
        MaskHighShift = 16;

    /// <summary>Ordered equality comparison on half values (-0 equals +0; false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__heq")]
    public static bool __heq(Half a, Half b) => a == b;

    /// <summary>Unordered equality comparison on half values (-0 equals +0; true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hequ")]
    public static bool __hequ(Half a, Half b) => !(a < b || a > b);

    /// <summary>Ordered greater-than-or-equal comparison on half values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hge")]
    public static bool __hge(Half a, Half b) => a >= b;

    /// <summary>Unordered greater-than-or-equal comparison on half values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgeu")]
    public static bool __hgeu(Half a, Half b) => !(a < b);

    /// <summary>Ordered greater-than comparison on half values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgt")]
    public static bool __hgt(Half a, Half b) => a > b;

    /// <summary>Unordered greater-than comparison on half values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgtu")]
    public static bool __hgtu(Half a, Half b) => !(a <= b);

    /// <summary>Tests whether a half value is infinite, returning -1 for -inf, 1 for +inf, and 0 otherwise.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hisinf")]
    public static int __hisinf(Half a)
    {
        var bits = BitConverter.HalfToUInt16Bits(a);
        return bits == HalfNegInfBits ? -1 : bits == HalfInfBits ? 1 : 0;
    }

    /// <summary>Tests whether a half value is NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hisnan")]
    public static bool __hisnan(Half a) => Half.IsNaN(a);

    /// <summary>Ordered less-than-or-equal comparison on half values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hle")]
    public static bool __hle(Half a, Half b) => a <= b;

    /// <summary>Unordered less-than-or-equal comparison on half values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hleu")]
    public static bool __hleu(Half a, Half b) => !(a > b);

    /// <summary>Ordered less-than comparison on half values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hlt")]
    public static bool __hlt(Half a, Half b) => a < b;

    /// <summary>Unordered less-than comparison on half values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hltu")]
    public static bool __hltu(Half a, Half b) => !(a >= b);

    /// <summary>Maximum of two half values: returns the non-NaN operand if only one is NaN, NaN if both are NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax")]
    public static Half __hmax(Half a, Half b) => MaxHalf(a, b, propagateNan: false);

    /// <summary>Maximum of two half values: returns NaN if either operand is NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax_nan")]
    public static Half __hmax_nan(Half a, Half b) => MaxHalf(a, b, propagateNan: true);

    /// <summary>Minimum of two half values: returns the non-NaN operand if only one is NaN, NaN if both are NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin")]
    public static Half __hmin(Half a, Half b) => MinHalf(a, b, propagateNan: false);

    /// <summary>Minimum of two half values: returns NaN if either operand is NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin_nan")]
    public static Half __hmin_nan(Half a, Half b) => MinHalf(a, b, propagateNan: true);

    /// <summary>Ordered inequality comparison on half values (-0 equals +0; false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hne")]
    public static bool __hne(Half a, Half b) => a < b || a > b;

    /// <summary>Unordered inequality comparison on half values (-0 equals +0; true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__COMPARISON.html.
    /// </remarks>
    [CudaName("__hneu")]
    public static bool __hneu(Half a, Half b) => a != b;

    /// <summary>Returns true if both components of half2 satisfy ordered equality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbeq2")]
    public static bool __hbeq2(Half2 a, Half2 b) => __heq(a.x, b.x) && __heq(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy unordered equality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbequ2")]
    public static bool __hbequ2(Half2 a, Half2 b) => __hequ(a.x, b.x) && __hequ(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy ordered greater-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbge2")]
    public static bool __hbge2(Half2 a, Half2 b) => __hge(a.x, b.x) && __hge(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy unordered greater-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbgeu2")]
    public static bool __hbgeu2(Half2 a, Half2 b) => __hgeu(a.x, b.x) && __hgeu(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy ordered greater-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbgt2")]
    public static bool __hbgt2(Half2 a, Half2 b) => __hgt(a.x, b.x) && __hgt(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy unordered greater-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbgtu2")]
    public static bool __hbgtu2(Half2 a, Half2 b) => __hgtu(a.x, b.x) && __hgtu(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy ordered less-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hble2")]
    public static bool __hble2(Half2 a, Half2 b) => __hle(a.x, b.x) && __hle(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy unordered less-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbleu2")]
    public static bool __hbleu2(Half2 a, Half2 b) => __hleu(a.x, b.x) && __hleu(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy ordered less-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hblt2")]
    public static bool __hblt2(Half2 a, Half2 b) => __hlt(a.x, b.x) && __hlt(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy unordered less-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbltu2")]
    public static bool __hbltu2(Half2 a, Half2 b) => __hltu(a.x, b.x) && __hltu(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy ordered inequality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbne2")]
    public static bool __hbne2(Half2 a, Half2 b) => __hne(a.x, b.x) && __hne(a.y, b.y);

    /// <summary>Returns true if both components of half2 satisfy unordered inequality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbneu2")]
    public static bool __hbneu2(Half2 a, Half2 b) => __hneu(a.x, b.x) && __hneu(a.y, b.y);

    /// <summary>Componentwise ordered equality on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__heq2")]
    public static Half2 __heq2(Half2 a, Half2 b) => HalfBoolPair(__heq(a.x, b.x), __heq(a.y, b.y));

    /// <summary>Componentwise ordered equality mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__heq2_mask")]
    public static uint __heq2_mask(Half2 a, Half2 b) => BoolMask(__heq(a.x, b.x), __heq(a.y, b.y));

    /// <summary>Componentwise unordered equality on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hequ2")]
    public static Half2 __hequ2(Half2 a, Half2 b) => HalfBoolPair(__hequ(a.x, b.x), __hequ(a.y, b.y));

    /// <summary>Componentwise unordered equality mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hequ2_mask")]
    public static uint __hequ2_mask(Half2 a, Half2 b) => BoolMask(__hequ(a.x, b.x), __hequ(a.y, b.y));

    /// <summary>Componentwise ordered greater-than-or-equal on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hge2")]
    public static Half2 __hge2(Half2 a, Half2 b) => HalfBoolPair(__hge(a.x, b.x), __hge(a.y, b.y));

    /// <summary>Componentwise ordered greater-than-or-equal mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hge2_mask")]
    public static uint __hge2_mask(Half2 a, Half2 b) => BoolMask(__hge(a.x, b.x), __hge(a.y, b.y));

    /// <summary>Componentwise unordered greater-than-or-equal on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgeu2")]
    public static Half2 __hgeu2(Half2 a, Half2 b) => HalfBoolPair(__hgeu(a.x, b.x), __hgeu(a.y, b.y));

    /// <summary>Componentwise unordered greater-than-or-equal mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgeu2_mask")]
    public static uint __hgeu2_mask(Half2 a, Half2 b) => BoolMask(__hgeu(a.x, b.x), __hgeu(a.y, b.y));

    /// <summary>Componentwise ordered greater-than on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgt2")]
    public static Half2 __hgt2(Half2 a, Half2 b) => HalfBoolPair(__hgt(a.x, b.x), __hgt(a.y, b.y));

    /// <summary>Componentwise ordered greater-than mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgt2_mask")]
    public static uint __hgt2_mask(Half2 a, Half2 b) => BoolMask(__hgt(a.x, b.x), __hgt(a.y, b.y));

    /// <summary>Componentwise unordered greater-than on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgtu2")]
    public static Half2 __hgtu2(Half2 a, Half2 b) => HalfBoolPair(__hgtu(a.x, b.x), __hgtu(a.y, b.y));

    /// <summary>Componentwise unordered greater-than mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgtu2_mask")]
    public static uint __hgtu2_mask(Half2 a, Half2 b) => BoolMask(__hgtu(a.x, b.x), __hgtu(a.y, b.y));

    /// <summary>Componentwise NaN test on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hisnan2")]
    public static Half2 __hisnan2(Half2 a) => HalfBoolPair(__hisnan(a.x), __hisnan(a.y));

    /// <summary>Componentwise ordered less-than-or-equal on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hle2")]
    public static Half2 __hle2(Half2 a, Half2 b) => HalfBoolPair(__hle(a.x, b.x), __hle(a.y, b.y));

    /// <summary>Componentwise ordered less-than-or-equal mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hle2_mask")]
    public static uint __hle2_mask(Half2 a, Half2 b) => BoolMask(__hle(a.x, b.x), __hle(a.y, b.y));

    /// <summary>Componentwise unordered less-than-or-equal on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hleu2")]
    public static Half2 __hleu2(Half2 a, Half2 b) => HalfBoolPair(__hleu(a.x, b.x), __hleu(a.y, b.y));

    /// <summary>Componentwise unordered less-than-or-equal mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hleu2_mask")]
    public static uint __hleu2_mask(Half2 a, Half2 b) => BoolMask(__hleu(a.x, b.x), __hleu(a.y, b.y));

    /// <summary>Componentwise ordered less-than on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hlt2")]
    public static Half2 __hlt2(Half2 a, Half2 b) => HalfBoolPair(__hlt(a.x, b.x), __hlt(a.y, b.y));

    /// <summary>Componentwise ordered less-than mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hlt2_mask")]
    public static uint __hlt2_mask(Half2 a, Half2 b) => BoolMask(__hlt(a.x, b.x), __hlt(a.y, b.y));

    /// <summary>Componentwise unordered less-than on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hltu2")]
    public static Half2 __hltu2(Half2 a, Half2 b) => HalfBoolPair(__hltu(a.x, b.x), __hltu(a.y, b.y));

    /// <summary>Componentwise unordered less-than mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hltu2_mask")]
    public static uint __hltu2_mask(Half2 a, Half2 b) => BoolMask(__hltu(a.x, b.x), __hltu(a.y, b.y));

    /// <summary>Componentwise maximum of two half2 values (one NaN returns the other; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands in a component are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax2")]
    public static Half2 __hmax2(Half2 a, Half2 b) =>
        new(MaxHalf(a.x, b.x, propagateNan: false), MaxHalf(a.y, b.y, propagateNan: false));

    /// <summary>Componentwise maximum of two half2 values (propagates NaN; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand in a component is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax2_nan")]
    public static Half2 __hmax2_nan(Half2 a, Half2 b) =>
        new(MaxHalf(a.x, b.x, propagateNan: true), MaxHalf(a.y, b.y, propagateNan: true));

    /// <summary>Componentwise minimum of two half2 values (one NaN returns the other; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands in a component are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin2")]
    public static Half2 __hmin2(Half2 a, Half2 b) =>
        new(MinHalf(a.x, b.x, propagateNan: false), MinHalf(a.y, b.y, propagateNan: false));

    /// <summary>Componentwise minimum of two half2 values (propagates NaN; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand in a component is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin2_nan")]
    public static Half2 __hmin2_nan(Half2 a, Half2 b) =>
        new(MinHalf(a.x, b.x, propagateNan: true), MinHalf(a.y, b.y, propagateNan: true));

    /// <summary>Componentwise ordered inequality on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hne2")]
    public static Half2 __hne2(Half2 a, Half2 b) => HalfBoolPair(__hne(a.x, b.x), __hne(a.y, b.y));

    /// <summary>Componentwise ordered inequality mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hne2_mask")]
    public static uint __hne2_mask(Half2 a, Half2 b) => BoolMask(__hne(a.x, b.x), __hne(a.y, b.y));

    /// <summary>Componentwise unordered inequality on half2, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hneu2")]
    public static Half2 __hneu2(Half2 a, Half2 b) => HalfBoolPair(__hneu(a.x, b.x), __hneu(a.y, b.y));

    /// <summary>Componentwise unordered inequality mask on half2 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__COMPARISON.html.
    /// </remarks>
    [CudaName("__hneu2_mask")]
    public static uint __hneu2_mask(Half2 a, Half2 b) => BoolMask(__hneu(a.x, b.x), __hneu(a.y, b.y));

    /// <summary>Ordered equality comparison on bfloat16 values (-0 equals +0; false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__heq")]
    public static bool __heq(BFloat16 a, BFloat16 b) => a == b;

    /// <summary>Unordered equality comparison on bfloat16 values (-0 equals +0; true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hequ")]
    public static bool __hequ(BFloat16 a, BFloat16 b) => !(a < b || a > b);

    /// <summary>Ordered greater-than-or-equal comparison on bfloat16 values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hge")]
    public static bool __hge(BFloat16 a, BFloat16 b) => a >= b;

    /// <summary>Unordered greater-than-or-equal comparison on bfloat16 values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgeu")]
    public static bool __hgeu(BFloat16 a, BFloat16 b) => !(a < b);

    /// <summary>Ordered greater-than comparison on bfloat16 values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgt")]
    public static bool __hgt(BFloat16 a, BFloat16 b) => a > b;

    /// <summary>Unordered greater-than comparison on bfloat16 values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgtu")]
    public static bool __hgtu(BFloat16 a, BFloat16 b) => !(a <= b);

    /// <summary>Tests whether a bfloat16 value is infinite, returning -1 for -inf, 1 for +inf, and 0 otherwise.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hisinf")]
    public static int __hisinf(BFloat16 a) =>
        a.Bits == BFloat16NegInfBits ? -1 : a.Bits == BFloat16InfBits ? 1 : 0;

    /// <summary>Tests whether a bfloat16 value is NaN.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hisnan")]
    public static bool __hisnan(BFloat16 a) => IsBFloat16Nan(a);

    /// <summary>Ordered less-than-or-equal comparison on bfloat16 values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hle")]
    public static bool __hle(BFloat16 a, BFloat16 b) => a <= b;

    /// <summary>Unordered less-than-or-equal comparison on bfloat16 values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hleu")]
    public static bool __hleu(BFloat16 a, BFloat16 b) => !(a > b);

    /// <summary>Ordered less-than comparison on bfloat16 values (false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hlt")]
    public static bool __hlt(BFloat16 a, BFloat16 b) => a < b;

    /// <summary>Unordered less-than comparison on bfloat16 values (true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hltu")]
    public static bool __hltu(BFloat16 a, BFloat16 b) => !(a >= b);

    /// <summary>Maximum of two bfloat16 values: returns the non-NaN operand if only one is NaN, NaN if both are NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax")]
    public static BFloat16 __hmax(BFloat16 a, BFloat16 b) => MaxBFloat16(a, b, propagateNan: false);

    /// <summary>Maximum of two bfloat16 values: returns NaN if either operand is NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax_nan")]
    public static BFloat16 __hmax_nan(BFloat16 a, BFloat16 b) => MaxBFloat16(a, b, propagateNan: true);

    /// <summary>Minimum of two bfloat16 values: returns the non-NaN operand if only one is NaN, NaN if both are NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin")]
    public static BFloat16 __hmin(BFloat16 a, BFloat16 b) => MinBFloat16(a, b, propagateNan: false);

    /// <summary>Minimum of two bfloat16 values: returns NaN if either operand is NaN, and treats +0 as greater than -0.</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin_nan")]
    public static BFloat16 __hmin_nan(BFloat16 a, BFloat16 b) => MinBFloat16(a, b, propagateNan: true);

    /// <summary>Ordered inequality comparison on bfloat16 values (-0 equals +0; false if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hne")]
    public static bool __hne(BFloat16 a, BFloat16 b) => a < b || a > b;

    /// <summary>Unordered inequality comparison on bfloat16 values (-0 equals +0; true if either operand is NaN).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__COMPARISON.html.
    /// </remarks>
    [CudaName("__hneu")]
    public static bool __hneu(BFloat16 a, BFloat16 b) => a != b;

    /// <summary>Returns true if both components of bfloat162 satisfy ordered equality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbeq2")]
    public static bool __hbeq2(BFloat16x2 a, BFloat16x2 b) => __heq(a.x, b.x) && __heq(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy unordered equality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbequ2")]
    public static bool __hbequ2(BFloat16x2 a, BFloat16x2 b) => __hequ(a.x, b.x) && __hequ(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy ordered greater-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbge2")]
    public static bool __hbge2(BFloat16x2 a, BFloat16x2 b) => __hge(a.x, b.x) && __hge(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy unordered greater-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbgeu2")]
    public static bool __hbgeu2(BFloat16x2 a, BFloat16x2 b) => __hgeu(a.x, b.x) && __hgeu(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy ordered greater-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbgt2")]
    public static bool __hbgt2(BFloat16x2 a, BFloat16x2 b) => __hgt(a.x, b.x) && __hgt(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy unordered greater-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbgtu2")]
    public static bool __hbgtu2(BFloat16x2 a, BFloat16x2 b) => __hgtu(a.x, b.x) && __hgtu(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy ordered less-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hble2")]
    public static bool __hble2(BFloat16x2 a, BFloat16x2 b) => __hle(a.x, b.x) && __hle(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy unordered less-than-or-equal.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbleu2")]
    public static bool __hbleu2(BFloat16x2 a, BFloat16x2 b) => __hleu(a.x, b.x) && __hleu(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy ordered less-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hblt2")]
    public static bool __hblt2(BFloat16x2 a, BFloat16x2 b) => __hlt(a.x, b.x) && __hlt(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy unordered less-than.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbltu2")]
    public static bool __hbltu2(BFloat16x2 a, BFloat16x2 b) => __hltu(a.x, b.x) && __hltu(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy ordered inequality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbne2")]
    public static bool __hbne2(BFloat16x2 a, BFloat16x2 b) => __hne(a.x, b.x) && __hne(a.y, b.y);

    /// <summary>Returns true if both components of bfloat162 satisfy unordered inequality.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hbneu2")]
    public static bool __hbneu2(BFloat16x2 a, BFloat16x2 b) => __hneu(a.x, b.x) && __hneu(a.y, b.y);

    /// <summary>Componentwise ordered equality on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__heq2")]
    public static BFloat16x2 __heq2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__heq(a.x, b.x), __heq(a.y, b.y));

    /// <summary>Componentwise ordered equality mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__heq2_mask")]
    public static uint __heq2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__heq(a.x, b.x), __heq(a.y, b.y));

    /// <summary>Componentwise unordered equality on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hequ2")]
    public static BFloat16x2 __hequ2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hequ(a.x, b.x), __hequ(a.y, b.y));

    /// <summary>Componentwise unordered equality mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hequ2_mask")]
    public static uint __hequ2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hequ(a.x, b.x), __hequ(a.y, b.y));

    /// <summary>Componentwise ordered greater-than-or-equal on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hge2")]
    public static BFloat16x2 __hge2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hge(a.x, b.x), __hge(a.y, b.y));

    /// <summary>Componentwise ordered greater-than-or-equal mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hge2_mask")]
    public static uint __hge2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hge(a.x, b.x), __hge(a.y, b.y));

    /// <summary>Componentwise unordered greater-than-or-equal on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgeu2")]
    public static BFloat16x2 __hgeu2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hgeu(a.x, b.x), __hgeu(a.y, b.y));

    /// <summary>Componentwise unordered greater-than-or-equal mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgeu2_mask")]
    public static uint __hgeu2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hgeu(a.x, b.x), __hgeu(a.y, b.y));

    /// <summary>Componentwise ordered greater-than on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgt2")]
    public static BFloat16x2 __hgt2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hgt(a.x, b.x), __hgt(a.y, b.y));

    /// <summary>Componentwise ordered greater-than mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgt2_mask")]
    public static uint __hgt2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hgt(a.x, b.x), __hgt(a.y, b.y));

    /// <summary>Componentwise unordered greater-than on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgtu2")]
    public static BFloat16x2 __hgtu2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hgtu(a.x, b.x), __hgtu(a.y, b.y));

    /// <summary>Componentwise unordered greater-than mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hgtu2_mask")]
    public static uint __hgtu2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hgtu(a.x, b.x), __hgtu(a.y, b.y));

    /// <summary>Componentwise NaN test on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hisnan2")]
    public static BFloat16x2 __hisnan2(BFloat16x2 a) => BFloat16BoolPair(__hisnan(a.x), __hisnan(a.y));

    /// <summary>Componentwise ordered less-than-or-equal on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hle2")]
    public static BFloat16x2 __hle2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hle(a.x, b.x), __hle(a.y, b.y));

    /// <summary>Componentwise ordered less-than-or-equal mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hle2_mask")]
    public static uint __hle2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hle(a.x, b.x), __hle(a.y, b.y));

    /// <summary>Componentwise unordered less-than-or-equal on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hleu2")]
    public static BFloat16x2 __hleu2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hleu(a.x, b.x), __hleu(a.y, b.y));

    /// <summary>Componentwise unordered less-than-or-equal mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hleu2_mask")]
    public static uint __hleu2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hleu(a.x, b.x), __hleu(a.y, b.y));

    /// <summary>Componentwise ordered less-than on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hlt2")]
    public static BFloat16x2 __hlt2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hlt(a.x, b.x), __hlt(a.y, b.y));

    /// <summary>Componentwise ordered less-than mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hlt2_mask")]
    public static uint __hlt2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hlt(a.x, b.x), __hlt(a.y, b.y));

    /// <summary>Componentwise unordered less-than on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hltu2")]
    public static BFloat16x2 __hltu2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hltu(a.x, b.x), __hltu(a.y, b.y));

    /// <summary>Componentwise unordered less-than mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hltu2_mask")]
    public static uint __hltu2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hltu(a.x, b.x), __hltu(a.y, b.y));

    /// <summary>Componentwise maximum of two bfloat162 values (one NaN returns the other; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands in a component are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax2")]
    public static BFloat16x2 __hmax2(BFloat16x2 a, BFloat16x2 b) =>
        new(MaxBFloat16(a.x, b.x, propagateNan: false), MaxBFloat16(a.y, b.y, propagateNan: false));

    /// <summary>Componentwise maximum of two bfloat162 values (propagates NaN; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand in a component is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmax2_nan")]
    public static BFloat16x2 __hmax2_nan(BFloat16x2 a, BFloat16x2 b) =>
        new(MaxBFloat16(a.x, b.x, propagateNan: true), MaxBFloat16(a.y, b.y, propagateNan: true));

    /// <summary>Componentwise minimum of two bfloat162 values (one NaN returns the other; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when both operands in a component are NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin2")]
    public static BFloat16x2 __hmin2(BFloat16x2 a, BFloat16x2 b) =>
        new(MinBFloat16(a.x, b.x, propagateNan: false), MinBFloat16(a.y, b.y, propagateNan: false));

    /// <summary>Componentwise minimum of two bfloat162 values (propagates NaN; +0 &gt; -0).</summary>
    /// <remarks>
    /// Result: exact (canonical NaN when either operand in a component is NaN).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hmin2_nan")]
    public static BFloat16x2 __hmin2_nan(BFloat16x2 a, BFloat16x2 b) =>
        new(MinBFloat16(a.x, b.x, propagateNan: true), MinBFloat16(a.y, b.y, propagateNan: true));

    /// <summary>Componentwise ordered inequality on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hne2")]
    public static BFloat16x2 __hne2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hne(a.x, b.x), __hne(a.y, b.y));

    /// <summary>Componentwise ordered inequality mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hne2_mask")]
    public static uint __hne2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hne(a.x, b.x), __hne(a.y, b.y));

    /// <summary>Componentwise unordered inequality on bfloat162, returning 1.0 or 0.0 per component.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hneu2")]
    public static BFloat16x2 __hneu2(BFloat16x2 a, BFloat16x2 b) => BFloat16BoolPair(__hneu(a.x, b.x), __hneu(a.y, b.y));

    /// <summary>Componentwise unordered inequality mask on bfloat162 (0xFFFF per true component, x in low 16 bits).</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__COMPARISON.html.
    /// </remarks>
    [CudaName("__hneu2_mask")]
    public static uint __hneu2_mask(BFloat16x2 a, BFloat16x2 b) => BoolMask(__hneu(a.x, b.x), __hneu(a.y, b.y));

    private static bool IsBFloat16Nan(BFloat16 value) => (value.Bits & BFloat16MagnitudeMask) > BFloat16InfBits;

    private static Half2 HalfBoolPair(bool x, bool y) => new(x ? Half.One : Half.Zero, y ? Half.One : Half.Zero);

    private static BFloat16x2 BFloat16BoolPair(bool x, bool y) => new(x ? BFloat16One : BFloat16Zero, y ? BFloat16One : BFloat16Zero);

    private static uint BoolMask(bool x, bool y) => (x ? MaskTrue : 0u) | (y ? MaskTrue << MaskHighShift : 0u);

    private static Half MaxHalf(Half a, Half b, bool propagateNan)
    {
        var aNan = Half.IsNaN(a);
        var bNan = Half.IsNaN(b);
        if (propagateNan)
        {
            if (aNan || bNan)
            {
                return BitConverter.UInt16BitsToHalf(HalfCanonicalNan);
            }
        }
        else if (aNan)
        {
            return bNan ? BitConverter.UInt16BitsToHalf(HalfCanonicalNan) : b;
        }
        else if (bNan)
        {
            return a;
        }

        if (a == b)
        {
            return Half.IsNegative(a) ? b : a;
        }

        return a > b ? a : b;
    }

    private static Half MinHalf(Half a, Half b, bool propagateNan)
    {
        var aNan = Half.IsNaN(a);
        var bNan = Half.IsNaN(b);
        if (propagateNan)
        {
            if (aNan || bNan)
            {
                return BitConverter.UInt16BitsToHalf(HalfCanonicalNan);
            }
        }
        else if (aNan)
        {
            return bNan ? BitConverter.UInt16BitsToHalf(HalfCanonicalNan) : b;
        }
        else if (bNan)
        {
            return a;
        }

        if (a == b)
        {
            return Half.IsNegative(a) ? a : b;
        }

        return a < b ? a : b;
    }

    private static BFloat16 MaxBFloat16(BFloat16 a, BFloat16 b, bool propagateNan)
    {
        var aNan = IsBFloat16Nan(a);
        var bNan = IsBFloat16Nan(b);
        if (propagateNan)
        {
            if (aNan || bNan)
            {
                return new BFloat16(SmallFloatConversion.BFloat16CanonicalNan);
            }
        }
        else if (aNan)
        {
            return bNan ? new BFloat16(SmallFloatConversion.BFloat16CanonicalNan) : b;
        }
        else if (bNan)
        {
            return a;
        }

        if (a == b)
        {
            return (a.Bits & SmallFloatConversion.BFloat16SignMask) != 0 ? b : a;
        }

        return a > b ? a : b;
    }

    private static BFloat16 MinBFloat16(BFloat16 a, BFloat16 b, bool propagateNan)
    {
        var aNan = IsBFloat16Nan(a);
        var bNan = IsBFloat16Nan(b);
        if (propagateNan)
        {
            if (aNan || bNan)
            {
                return new BFloat16(SmallFloatConversion.BFloat16CanonicalNan);
            }
        }
        else if (aNan)
        {
            return bNan ? new BFloat16(SmallFloatConversion.BFloat16CanonicalNan) : b;
        }
        else if (bNan)
        {
            return a;
        }

        if (a == b)
        {
            return (a.Bits & SmallFloatConversion.BFloat16SignMask) != 0 ? a : b;
        }

        return a < b ? a : b;
    }
}
