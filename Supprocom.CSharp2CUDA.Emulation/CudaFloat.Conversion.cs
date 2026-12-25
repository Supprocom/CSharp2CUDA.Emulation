namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaFloat
{
    /// <summary>Converts a float to an int, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2int_rn")]
    public static int __float2int_rn(float x) =>
        (int)MathF.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a float to an int, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2int_rz")]
    public static int __float2int_rz(float x) =>
        (int)MathF.Truncate(x);

    /// <summary>Converts a float to an int, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2int_ru")]
    public static int __float2int_ru(float x) =>
        (int)MathF.Ceiling(x);

    /// <summary>Converts a float to an int, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2int_rd")]
    public static int __float2int_rd(float x) =>
        (int)MathF.Floor(x);

    /// <summary>Converts a float to an unsigned int, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2uint_rn")]
    public static uint __float2uint_rn(float x) =>
        (uint)MathF.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a float to an unsigned int, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2uint_rz")]
    public static uint __float2uint_rz(float x) =>
        (uint)MathF.Truncate(x);

    /// <summary>Converts a float to an unsigned int, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2uint_ru")]
    public static uint __float2uint_ru(float x) =>
        (uint)MathF.Ceiling(x);

    /// <summary>Converts a float to an unsigned int, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives 0.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2uint_rd")]
    public static uint __float2uint_rd(float x) =>
        (uint)MathF.Floor(x);

    /// <summary>Converts a float to a long, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ll_rn")]
    public static long __float2ll_rn(float x) =>
        float.IsNaN(x) ? long.MinValue : (long)MathF.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a float to a long, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ll_rz")]
    public static long __float2ll_rz(float x) =>
        float.IsNaN(x) ? long.MinValue : (long)MathF.Truncate(x);

    /// <summary>Converts a float to a long, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ll_ru")]
    public static long __float2ll_ru(float x) =>
        float.IsNaN(x) ? long.MinValue : (long)MathF.Ceiling(x);

    /// <summary>Converts a float to a long, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ll_rd")]
    public static long __float2ll_rd(float x) =>
        float.IsNaN(x) ? long.MinValue : (long)MathF.Floor(x);

    /// <summary>Converts a float to an unsigned long, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ull_rn")]
    public static ulong __float2ull_rn(float x) =>
        float.IsNaN(x) ? 0x8000000000000000 : (ulong)MathF.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a float to an unsigned long, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ull_rz")]
    public static ulong __float2ull_rz(float x) =>
        float.IsNaN(x) ? 0x8000000000000000 : (ulong)MathF.Truncate(x);

    /// <summary>Converts a float to an unsigned long, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ull_ru")]
    public static ulong __float2ull_ru(float x) =>
        float.IsNaN(x) ? 0x8000000000000000 : (ulong)MathF.Ceiling(x);

    /// <summary>Converts a float to an unsigned long, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__float2ull_rd")]
    public static ulong __float2ull_rd(float x) =>
        float.IsNaN(x) ? 0x8000000000000000 : (ulong)MathF.Floor(x);

    /// <summary>Converts a double to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_rn")]
    public static float __double2float_rn(double x) =>
        Narrow(x, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a double to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_rz")]
    public static float __double2float_rz(double x) =>
        Narrow(x, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a double to a float, rounding up.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_ru")]
    public static float __double2float_ru(double x) =>
        Narrow(x, ExactRounding.Mode.Up);

    /// <summary>Converts a double to a float, rounding down.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_rd")]
    public static float __double2float_rd(double x) =>
        Narrow(x, ExactRounding.Mode.Down);

    // A NaN or an infinity has no significand to round; .NET's conversion keeps what it is.
    private static float Narrow(double x, ExactRounding.Mode mode)
    {
        if (!double.IsFinite(x))
        {
            return (float)x;
        }

        var (negative, significand, exponent) = ExactRounding.Split(x);
        return ExactRounding.ToSingle(negative, significand, exponent, false, mode);
    }
}
