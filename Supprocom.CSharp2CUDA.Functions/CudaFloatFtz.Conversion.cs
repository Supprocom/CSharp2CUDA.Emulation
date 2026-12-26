namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaFloatFtz
{
    /// <summary>Converts a float to an int, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2int_rn")]
    public static int __float2int_rn(float x) => CudaFloat.__float2int_rn(Flush(x));

    /// <summary>Converts a float to an int, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2int_rz")]
    public static int __float2int_rz(float x) => CudaFloat.__float2int_rz(Flush(x));

    /// <summary>Converts a float to an int, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2int_ru")]
    public static int __float2int_ru(float x) => CudaFloat.__float2int_ru(Flush(x));

    /// <summary>Converts a float to an int, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2int_rd")]
    public static int __float2int_rd(float x) => CudaFloat.__float2int_rd(Flush(x));

    /// <summary>Converts a float to an unsigned int, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2uint_rn")]
    public static uint __float2uint_rn(float x) => CudaFloat.__float2uint_rn(Flush(x));

    /// <summary>Converts a float to an unsigned int, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2uint_rz")]
    public static uint __float2uint_rz(float x) => CudaFloat.__float2uint_rz(Flush(x));

    /// <summary>Converts a float to an unsigned int, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2uint_ru")]
    public static uint __float2uint_ru(float x) => CudaFloat.__float2uint_ru(Flush(x));

    /// <summary>Converts a float to an unsigned int, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2uint_rd")]
    public static uint __float2uint_rd(float x) => CudaFloat.__float2uint_rd(Flush(x));

    /// <summary>Converts a float to a long, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ll_rn")]
    public static long __float2ll_rn(float x) => CudaFloat.__float2ll_rn(Flush(x));

    /// <summary>Converts a float to a long, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ll_rz")]
    public static long __float2ll_rz(float x) => CudaFloat.__float2ll_rz(Flush(x));

    /// <summary>Converts a float to a long, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ll_ru")]
    public static long __float2ll_ru(float x) => CudaFloat.__float2ll_ru(Flush(x));

    /// <summary>Converts a float to a long, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ll_rd")]
    public static long __float2ll_rd(float x) => CudaFloat.__float2ll_rd(Flush(x));

    /// <summary>Converts a float to an unsigned long, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ull_rn")]
    public static ulong __float2ull_rn(float x) => CudaFloat.__float2ull_rn(Flush(x));

    /// <summary>Converts a float to an unsigned long, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ull_rz")]
    public static ulong __float2ull_rz(float x) => CudaFloat.__float2ull_rz(Flush(x));

    /// <summary>Converts a float to an unsigned long, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ull_ru")]
    public static ulong __float2ull_ru(float x) => CudaFloat.__float2ull_ru(Flush(x));

    /// <summary>Converts a float to an unsigned long, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// With -ftz=true: PTX ISA, cvt: "For cvt.ftz.dtype.f32 float-to-integer conversions and cvt.ftz.f32.f32
    /// float-to-float conversions with integer rounding, subnormal inputs are flushed to sign-preserving zero."
    /// </remarks>
    [CudaName("__float2ull_rd")]
    public static ulong __float2ull_rd(float x) => CudaFloat.__float2ull_rd(Flush(x));

    /// <summary>Converts a double to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// With -ftz=true: PTX ISA, cvt: "Modifier .ftz may be specified to flush single-precision subnormal inputs
    /// and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__double2float_rn")]
    public static float __double2float_rn(double x) => Flush(CudaFloat.__double2float_rn(x));

    /// <summary>Converts a double to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// With -ftz=true: PTX ISA, cvt: "Modifier .ftz may be specified to flush single-precision subnormal inputs
    /// and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__double2float_rz")]
    public static float __double2float_rz(double x) => Flush(CudaFloat.__double2float_rz(x));

    /// <summary>Converts a double to a float, rounding up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// With -ftz=true: PTX ISA, cvt: "Modifier .ftz may be specified to flush single-precision subnormal inputs
    /// and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__double2float_ru")]
    public static float __double2float_ru(double x) => Flush(CudaFloat.__double2float_ru(x));

    /// <summary>Converts a double to a float, rounding down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// With -ftz=true: PTX ISA, cvt: "Modifier .ftz may be specified to flush single-precision subnormal inputs
    /// and results to sign-preserving zero."
    /// </remarks>
    [CudaName("__double2float_rd")]
    public static float __double2float_rd(double x) => Flush(CudaFloat.__double2float_rd(x));
}
