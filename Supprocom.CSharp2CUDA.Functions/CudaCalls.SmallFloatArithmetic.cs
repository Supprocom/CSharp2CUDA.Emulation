using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754 binary16 bit-format constants (1 sign, 5 exponent, 10 fraction bits); with other values, half arithmetic no longer matches CUDA's __half.
    private const ushort
        HalfSignMask = 0x8000,
        HalfMagnitudeMask = 0x7FFF,
        HalfInfBits = 0x7C00,
        HalfCanonicalNan = 0x7E00;

    // UGG override: UGG7001
    // Why: these are the fixed IEEE 754 binary16 precision and exponent bounds; with other values, fused multiply-add rounding no longer matches CUDA's __half.
    private const int
        HalfPrecision = 11,
        HalfFractionBits = 10,
        HalfMinQuantum = -24,
        HalfMaxField = 30;

    // UGG override: UGG7001
    // Why: these are the fixed bfloat16 bit-format constants (1 sign, 8 exponent, 7 fraction bits); with other values, bfloat16 arithmetic no longer matches CUDA's __nv_bfloat16.
    private const ushort
        BFloat16InfBits = 0x7F80,
        BFloat16MagnitudeMask = 0x7FFF;

    // UGG override: UGG7001
    // Why: these are the fixed bfloat16 precision and exponent bounds; with other values, fused multiply-add rounding no longer matches CUDA's __nv_bfloat16.
    private const int
        BFloat16Precision = 8,
        BFloat16FractionBits = 7,
        BFloat16MinQuantum = -133,
        BFloat16MaxField = 254;

    private static readonly BFloat16 BFloat16Zero = new(0);
    private static readonly BFloat16 BFloat16One = new(SmallFloatConversion.BFloat16OneBits);

    /// <summary>Absolute value of a half value, clearing only the sign bit.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__habs")]
    public static Half __habs(Half a) =>
        BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(a) & HalfMagnitudeMask));

    /// <summary>Adds two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd")]
    public static Half __hadd(Half a, Half b) => a + b;

    /// <summary>Adds two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd_rn")]
    public static Half __hadd_rn(Half a, Half b) => a + b;

    /// <summary>Adds two half values rounded to nearest even and clamps the result to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.1.
    /// </remarks>
    [CudaName("__hadd_sat")]
    public static Half __hadd_sat(Half a, Half b) => SaturateHalf(a + b);

    /// <summary>Divides two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hdiv")]
    public static Half __hdiv(Half a, Half b) => a / b;

    /// <summary>Fused multiply-add a * b + c on half values with a single rounding to nearest even.</summary>
    /// <remarks>
    /// Result: exact product and sum rounded once to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hfma")]
    public static Half __hfma(Half a, Half b, Half c) => FmaHalf(a, b, c);

    /// <summary>Fused multiply-add a * b + c on half values with negative results clamped to +0.</summary>
    /// <remarks>
    /// Result: single rounding then ReLU; values below 0 and -0 return +0, NaN returns NaN (the sign of -0 under relu is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma_relu")]
    public static Half __hfma_relu(Half a, Half b, Half c) => ReluHalf(FmaHalf(a, b, c));

    /// <summary>Fused multiply-add a * b + c on half values with the result clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: single rounding then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma_sat")]
    public static Half __hfma_sat(Half a, Half b, Half c) => SaturateHalf(FmaHalf(a, b, c));

    /// <summary>Multiplies two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul")]
    public static Half __hmul(Half a, Half b) => a * b;

    /// <summary>Multiplies two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul_rn")]
    public static Half __hmul_rn(Half a, Half b) => a * b;

    /// <summary>Multiplies two half values rounded to nearest even and clamps the result to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.3.
    /// </remarks>
    [CudaName("__hmul_sat")]
    public static Half __hmul_sat(Half a, Half b) => SaturateHalf(a * b);

    /// <summary>Negates a half value by flipping only the sign bit.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hneg")]
    public static Half __hneg(Half a) =>
        BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(a) ^ HalfSignMask));

    /// <summary>Subtracts two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub")]
    public static Half __hsub(Half a, Half b) => a - b;

    /// <summary>Subtracts two half values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to IEEE 754 binary16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub_rn")]
    public static Half __hsub_rn(Half a, Half b) => a - b;

    /// <summary>Subtracts two half values rounded to nearest even and clamps the result to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.2.
    /// </remarks>
    [CudaName("__hsub_sat")]
    public static Half __hsub_sat(Half a, Half b) => SaturateHalf(a - b);

    /// <summary>Componentwise division of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__h2div")]
    public static Half2 __h2div(Half2 a, Half2 b) => new(a.x / b.x, a.y / b.y);

    /// <summary>Componentwise absolute value of a half2 pair, clearing only the sign bits.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits per component.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__habs2")]
    public static Half2 __habs2(Half2 a) => new(__habs(a.x), __habs(a.y));

    /// <summary>Componentwise addition of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd2")]
    public static Half2 __hadd2(Half2 a, Half2 b) => new(a.x + b.x, a.y + b.y);

    /// <summary>Componentwise addition of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd2_rn")]
    public static Half2 __hadd2_rn(Half2 a, Half2 b) => new(a.x + b.x, a.y + b.y);

    /// <summary>Componentwise addition of a half2 pair clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.1.
    /// </remarks>
    [CudaName("__hadd2_sat")]
    public static Half2 __hadd2_sat(Half2 a, Half2 b) => new(SaturateHalf(a.x + b.x), SaturateHalf(a.y + b.y));

    /// <summary>Complex multiply-add a * b + c on half2 pairs using two fused multiply-adds per component.</summary>
    /// <remarks>
    /// Result: x = __hfma(__hneg(a.y), b.y, __hfma(a.x, b.x, c.x)), y = __hfma(a.y, b.x, __hfma(a.x, b.y, c.y)).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hcmadd")]
    public static Half2 __hcmadd(Half2 a, Half2 b, Half2 c) =>
        new(
            FmaHalf(__hneg(a.y), b.y, FmaHalf(a.x, b.x, c.x)),
            FmaHalf(a.y, b.x, FmaHalf(a.x, b.y, c.y)));

    /// <summary>Componentwise fused multiply-add a * b + c on half2 pairs with a single rounding per component.</summary>
    /// <remarks>
    /// Result: exact product and sum rounded once per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hfma2")]
    public static Half2 __hfma2(Half2 a, Half2 b, Half2 c) => new(FmaHalf(a.x, b.x, c.x), FmaHalf(a.y, b.y, c.y));

    /// <summary>Componentwise fused multiply-add on half2 pairs with negative results clamped to +0.</summary>
    /// <remarks>
    /// Result: single rounding then ReLU per component; values below 0 and -0 return +0, NaN returns NaN (the sign of -0 under relu is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma2_relu")]
    public static Half2 __hfma2_relu(Half2 a, Half2 b, Half2 c) =>
        new(ReluHalf(FmaHalf(a.x, b.x, c.x)), ReluHalf(FmaHalf(a.y, b.y, c.y)));

    /// <summary>Componentwise fused multiply-add on half2 pairs clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: single rounding then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma2_sat")]
    public static Half2 __hfma2_sat(Half2 a, Half2 b, Half2 c) =>
        new(SaturateHalf(FmaHalf(a.x, b.x, c.x)), SaturateHalf(FmaHalf(a.y, b.y, c.y)));

    /// <summary>Componentwise multiplication of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul2")]
    public static Half2 __hmul2(Half2 a, Half2 b) => new(a.x * b.x, a.y * b.y);

    /// <summary>Componentwise multiplication of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul2_rn")]
    public static Half2 __hmul2_rn(Half2 a, Half2 b) => new(a.x * b.x, a.y * b.y);

    /// <summary>Componentwise multiplication of a half2 pair clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.3.
    /// </remarks>
    [CudaName("__hmul2_sat")]
    public static Half2 __hmul2_sat(Half2 a, Half2 b) => new(SaturateHalf(a.x * b.x), SaturateHalf(a.y * b.y));

    /// <summary>Componentwise negation of a half2 pair, flipping only the sign bits.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits per component.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hneg2")]
    public static Half2 __hneg2(Half2 a) => new(__hneg(a.x), __hneg(a.y));

    /// <summary>Componentwise subtraction of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub2")]
    public static Half2 __hsub2(Half2 a, Half2 b) => new(a.x - b.x, a.y - b.y);

    /// <summary>Componentwise subtraction of a half2 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub2_rn")]
    public static Half2 __hsub2_rn(Half2 a, Half2 b) => new(a.x - b.x, a.y - b.y);

    /// <summary>Componentwise subtraction of a half2 pair clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____HALF2__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.2.
    /// </remarks>
    [CudaName("__hsub2_sat")]
    public static Half2 __hsub2_sat(Half2 a, Half2 b) => new(SaturateHalf(a.x - b.x), SaturateHalf(a.y - b.y));

    /// <summary>Absolute value of a bfloat16 value, clearing only the sign bit.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__habs")]
    public static BFloat16 __habs(BFloat16 a) => new((ushort)(a.Bits & BFloat16MagnitudeMask));

    /// <summary>Adds two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd")]
    public static BFloat16 __hadd(BFloat16 a, BFloat16 b) => a + b;

    /// <summary>Adds two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd_rn")]
    public static BFloat16 __hadd_rn(BFloat16 a, BFloat16 b) => a + b;

    /// <summary>Adds two bfloat16 values rounded to nearest even and clamps the result to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.1.
    /// </remarks>
    [CudaName("__hadd_sat")]
    public static BFloat16 __hadd_sat(BFloat16 a, BFloat16 b) => SaturateBFloat16(a + b);

    /// <summary>Divides two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hdiv")]
    public static BFloat16 __hdiv(BFloat16 a, BFloat16 b) => a / b;

    /// <summary>Fused multiply-add a * b + c on bfloat16 values with a single rounding to nearest even.</summary>
    /// <remarks>
    /// Result: exact product and sum rounded once to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hfma")]
    public static BFloat16 __hfma(BFloat16 a, BFloat16 b, BFloat16 c) => FmaBFloat16(a, b, c);

    /// <summary>Fused multiply-add a * b + c on bfloat16 values with negative results clamped to +0.</summary>
    /// <remarks>
    /// Result: single rounding then ReLU; values below 0 and -0 return +0, NaN returns NaN (the sign of -0 under relu is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma_relu")]
    public static BFloat16 __hfma_relu(BFloat16 a, BFloat16 b, BFloat16 c) => ReluBFloat16(FmaBFloat16(a, b, c));

    /// <summary>Fused multiply-add a * b + c on bfloat16 values with the result clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: single rounding then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma_sat")]
    public static BFloat16 __hfma_sat(BFloat16 a, BFloat16 b, BFloat16 c) => SaturateBFloat16(FmaBFloat16(a, b, c));

    /// <summary>Multiplies two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul")]
    public static BFloat16 __hmul(BFloat16 a, BFloat16 b) => a * b;

    /// <summary>Multiplies two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul_rn")]
    public static BFloat16 __hmul_rn(BFloat16 a, BFloat16 b) => a * b;

    /// <summary>Multiplies two bfloat16 values rounded to nearest even and clamps the result to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.3.
    /// </remarks>
    [CudaName("__hmul_sat")]
    public static BFloat16 __hmul_sat(BFloat16 a, BFloat16 b) => SaturateBFloat16(a * b);

    /// <summary>Negates a bfloat16 value by flipping only the sign bit.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hneg")]
    public static BFloat16 __hneg(BFloat16 a) => -a;

    /// <summary>Subtracts two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub")]
    public static BFloat16 __hsub(BFloat16 a, BFloat16 b) => a - b;

    /// <summary>Subtracts two bfloat16 values rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded to bfloat16 round-to-nearest-even without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub_rn")]
    public static BFloat16 __hsub_rn(BFloat16 a, BFloat16 b) => a - b;

    /// <summary>Subtracts two bfloat16 values rounded to nearest even and clamps the result to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT16__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.2.
    /// </remarks>
    [CudaName("__hsub_sat")]
    public static BFloat16 __hsub_sat(BFloat16 a, BFloat16 b) => SaturateBFloat16(a - b);

    /// <summary>Componentwise division of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__h2div")]
    public static BFloat16x2 __h2div(BFloat16x2 a, BFloat16x2 b) => new(a.x / b.x, a.y / b.y);

    /// <summary>Componentwise absolute value of a bfloat162 pair, clearing only the sign bits.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits per component.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__habs2")]
    public static BFloat16x2 __habs2(BFloat16x2 a) => new(__habs(a.x), __habs(a.y));

    /// <summary>Componentwise addition of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd2")]
    public static BFloat16x2 __hadd2(BFloat16x2 a, BFloat16x2 b) => new(a.x + b.x, a.y + b.y);

    /// <summary>Componentwise addition of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hadd2_rn")]
    public static BFloat16x2 __hadd2_rn(BFloat16x2 a, BFloat16x2 b) => new(a.x + b.x, a.y + b.y);

    /// <summary>Componentwise addition of a bfloat162 pair clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.1.
    /// </remarks>
    [CudaName("__hadd2_sat")]
    public static BFloat16x2 __hadd2_sat(BFloat16x2 a, BFloat16x2 b) =>
        new(SaturateBFloat16(a.x + b.x), SaturateBFloat16(a.y + b.y));

    /// <summary>Complex multiply-add a * b + c on bfloat162 pairs mirroring the half2 two-FMA decomposition.</summary>
    /// <remarks>
    /// Result: x = __hfma(__hneg(a.y), b.y, __hfma(a.x, b.x, c.x)), y = __hfma(a.y, b.x, __hfma(a.x, b.y, c.y)). CUDA documents no FMA order for bfloat162.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html (and group__CUDA__MATH____HALF2__ARITHMETIC.html for the formula).
    /// </remarks>
    [CudaName("__hcmadd")]
    public static BFloat16x2 __hcmadd(BFloat16x2 a, BFloat16x2 b, BFloat16x2 c) =>
        new(
            FmaBFloat16(-a.y, b.y, FmaBFloat16(a.x, b.x, c.x)),
            FmaBFloat16(a.y, b.x, FmaBFloat16(a.x, b.y, c.y)));

    /// <summary>Componentwise fused multiply-add a * b + c on bfloat162 pairs with a single rounding per component.</summary>
    /// <remarks>
    /// Result: exact product and sum rounded once per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hfma2")]
    public static BFloat16x2 __hfma2(BFloat16x2 a, BFloat16x2 b, BFloat16x2 c) =>
        new(FmaBFloat16(a.x, b.x, c.x), FmaBFloat16(a.y, b.y, c.y));

    /// <summary>Componentwise fused multiply-add on bfloat162 pairs with negative results clamped to +0.</summary>
    /// <remarks>
    /// Result: single rounding then ReLU per component; values below 0 and -0 return +0, NaN returns NaN (the sign of -0 under relu is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma2_relu")]
    public static BFloat16x2 __hfma2_relu(BFloat16x2 a, BFloat16x2 b, BFloat16x2 c) =>
        new(ReluBFloat16(FmaBFloat16(a.x, b.x, c.x)), ReluBFloat16(FmaBFloat16(a.y, b.y, c.y)));

    /// <summary>Componentwise fused multiply-add on bfloat162 pairs clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: single rounding then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.4.
    /// </remarks>
    [CudaName("__hfma2_sat")]
    public static BFloat16x2 __hfma2_sat(BFloat16x2 a, BFloat16x2 b, BFloat16x2 c) =>
        new(SaturateBFloat16(FmaBFloat16(a.x, b.x, c.x)), SaturateBFloat16(FmaBFloat16(a.y, b.y, c.y)));

    /// <summary>Componentwise multiplication of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul2")]
    public static BFloat16x2 __hmul2(BFloat16x2 a, BFloat16x2 b) => new(a.x * b.x, a.y * b.y);

    /// <summary>Componentwise multiplication of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hmul2_rn")]
    public static BFloat16x2 __hmul2_rn(BFloat16x2 a, BFloat16x2 b) => new(a.x * b.x, a.y * b.y);

    /// <summary>Componentwise multiplication of a bfloat162 pair clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.3.
    /// </remarks>
    [CudaName("__hmul2_sat")]
    public static BFloat16x2 __hmul2_sat(BFloat16x2 a, BFloat16x2 b) =>
        new(SaturateBFloat16(a.x * b.x), SaturateBFloat16(a.y * b.y));

    /// <summary>Componentwise negation of a bfloat162 pair, flipping only the sign bits.</summary>
    /// <remarks>
    /// Result: exact; preserves NaN payload bits per component.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hneg2")]
    public static BFloat16x2 __hneg2(BFloat16x2 a) => new(-a.x, -a.y);

    /// <summary>Componentwise subtraction of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub2")]
    public static BFloat16x2 __hsub2(BFloat16x2 a, BFloat16x2 b) => new(a.x - b.x, a.y - b.y);

    /// <summary>Componentwise subtraction of a bfloat162 pair rounded once to nearest even.</summary>
    /// <remarks>
    /// Result: correctly rounded per component without flushing subnormals.
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html.
    /// </remarks>
    [CudaName("__hsub2_rn")]
    public static BFloat16x2 __hsub2_rn(BFloat16x2 a, BFloat16x2 b) => new(a.x - b.x, a.y - b.y);

    /// <summary>Componentwise subtraction of a bfloat162 pair clamped to [0, 1].</summary>
    /// <remarks>
    /// Result: correctly rounded then saturated per component; NaN, values below 0, and -0 return +0 (the sign of -0 under sat is not specified by CUDA docs).
    /// Source: CUDA Math API, group__CUDA__MATH____BFLOAT162__ARITHMETIC.html; PTX ISA 9.5 §9.7.4.2.
    /// </remarks>
    [CudaName("__hsub2_sat")]
    public static BFloat16x2 __hsub2_sat(BFloat16x2 a, BFloat16x2 b) =>
        new(SaturateBFloat16(a.x - b.x), SaturateBFloat16(a.y - b.y));

    private static Half SaturateHalf(Half value) =>
        !(value > Half.Zero) ? Half.Zero : value > Half.One ? Half.One : value;

    private static Half ReluHalf(Half value) =>
        Half.IsNaN(value) ? BitConverter.UInt16BitsToHalf(HalfCanonicalNan) : !(value > Half.Zero) ? Half.Zero : value;

    private static BFloat16 SaturateBFloat16(BFloat16 value) =>
        !(value > BFloat16Zero) ? BFloat16Zero : value > BFloat16One ? BFloat16One : value;

    private static BFloat16 ReluBFloat16(BFloat16 value) =>
        IsBFloat16Nan(value) ? new BFloat16(SmallFloatConversion.BFloat16CanonicalNan) : !(value > BFloat16Zero) ? BFloat16Zero : value;

    private static Half FmaHalf(Half a, Half b, Half c)
    {
        var ad = (double)a;
        var bd = (double)b;
        var cd = (double)c;
        if (!double.IsFinite(ad) || !double.IsFinite(bd) || !double.IsFinite(cd))
        {
            var special = (ad * bd) + cd;
            return double.IsNaN(special) ? BitConverter.UInt16BitsToHalf(HalfCanonicalNan) : (Half)special;
        }

        var sum = ExactValue.Sum(ExactValue.Product(ad, bd), ExactValue.Of(cd), ExactRounding.Mode.NearestEven);
        return BitConverter.UInt16BitsToHalf(
            RoundExactTo16Bit(sum, HalfPrecision, HalfMinQuantum, HalfMaxField, HalfFractionBits, HalfInfBits));
    }

    private static BFloat16 FmaBFloat16(BFloat16 a, BFloat16 b, BFloat16 c)
    {
        var ad = (double)a.ToSingle();
        var bd = (double)b.ToSingle();
        var cd = (double)c.ToSingle();
        if (!double.IsFinite(ad) || !double.IsFinite(bd) || !double.IsFinite(cd))
        {
            var special = (ad * bd) + cd;
            return double.IsNaN(special)
                ? new BFloat16(SmallFloatConversion.BFloat16CanonicalNan)
                : SmallFloatConversion.DoubleToBFloat16(special);
        }

        var sum = ExactValue.Sum(ExactValue.Product(ad, bd), ExactValue.Of(cd), ExactRounding.Mode.NearestEven);
        return new BFloat16(
            RoundExactTo16Bit(sum, BFloat16Precision, BFloat16MinQuantum, BFloat16MaxField, BFloat16FractionBits, BFloat16InfBits));
    }

    private static ushort RoundExactTo16Bit(
        ExactValue value, int precision, int minQuantum, int maxField, int fractionBits, ushort infBits)
    {
        var sign = value.Negative ? HalfSignMask : (ushort)0;
        if (value.Significand == 0 && !value.Sticky)
        {
            return sign;
        }

        var uint128Bits = Unsafe.SizeOf<UInt128>() * 8;
        var length = uint128Bits - (int)UInt128.LeadingZeroCount(value.Significand);
        var quantum = Math.Max(value.Exponent + length - precision, minQuantum);
        var field = quantum - minQuantum;
        if (field >= maxField)
        {
            return (ushort)(sign | infBits);
        }

        var shift = quantum - value.Exponent;
        ulong kept;
        bool half;
        bool rest;
        if (shift <= 0)
        {
            (kept, half, rest) = ((ulong)(value.Significand << -shift), false, value.Sticky);
        }
        else if (shift <= uint128Bits)
        {
            var guard = value.Significand >> (shift - 1);
            kept = (ulong)(guard >> 1);
            half = ((ulong)guard & 1UL) != 0;
            rest = value.Sticky || (value.Significand & ((UInt128.One << (shift - 1)) - 1)) != 0;
        }
        else
        {
            (kept, half, rest) = (0, false, true);
        }

        if (half && (rest || (kept & 1UL) != 0))
        {
            kept++;
        }

        var bits = (field << fractionBits) + (int)kept;
        return (ushort)(sign | (bits >= infBits ? infBits : bits));
    }
}
