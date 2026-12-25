namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class Cuda
{
    /// <summary>Reads the bits of a float as an int.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__float_as_int")]
    public static int __float_as_int(float x) =>
        BitConverter.SingleToInt32Bits(x);

    /// <summary>Reads the bits of a float as an unsigned int.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__float_as_uint")]
    public static uint __float_as_uint(float x) =>
        BitConverter.SingleToUInt32Bits(x);

    /// <summary>Reads the bits of an int as a float.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__int_as_float")]
    public static float __int_as_float(int x) =>
        BitConverter.Int32BitsToSingle(x);

    /// <summary>Reads the bits of an unsigned int as a float.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__uint_as_float")]
    public static float __uint_as_float(uint x) =>
        BitConverter.UInt32BitsToSingle(x);

    /// <summary>Reads the bits of a double as a long.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__double_as_longlong")]
    public static long __double_as_longlong(double x) =>
        BitConverter.DoubleToInt64Bits(x);

    /// <summary>Reads the bits of a long as a double.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__longlong_as_double")]
    public static double __longlong_as_double(long x) =>
        BitConverter.Int64BitsToDouble(x);

    /// <summary>Gives the upper 32 bits of a double.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__double2hiint")]
    public static int __double2hiint(double x) =>
        (int)(BitConverter.DoubleToInt64Bits(x) >> 32);

    /// <summary>Gives the lower 32 bits of a double.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__double2loint")]
    public static int __double2loint(double x) =>
        (int)BitConverter.DoubleToInt64Bits(x);

    /// <summary>Puts a double together from its upper and lower 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__hiloint2double")]
    public static double __hiloint2double(int hi, int lo) =>
        BitConverter.Int64BitsToDouble(((long)hi << 32) | (uint)lo);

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

    /// <summary>Converts a double to an int, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2int_rn")]
    public static int __double2int_rn(double x) =>
        double.IsNaN(x) ? int.MinValue : (int)Math.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a double to an int, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2int_rz")]
    public static int __double2int_rz(double x) =>
        double.IsNaN(x) ? int.MinValue : (int)Math.Truncate(x);

    /// <summary>Converts a double to an int, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2int_ru")]
    public static int __double2int_ru(double x) =>
        double.IsNaN(x) ? int.MinValue : (int)Math.Ceiling(x);

    /// <summary>Converts a double to an int, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2int_rd")]
    public static int __double2int_rd(double x) =>
        double.IsNaN(x) ? int.MinValue : (int)Math.Floor(x);

    /// <summary>Converts a double to an unsigned int, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2uint_rn")]
    public static uint __double2uint_rn(double x) =>
        double.IsNaN(x) ? 0x80000000 : (uint)Math.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a double to an unsigned int, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2uint_rz")]
    public static uint __double2uint_rz(double x) =>
        double.IsNaN(x) ? 0x80000000 : (uint)Math.Truncate(x);

    /// <summary>Converts a double to an unsigned int, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2uint_ru")]
    public static uint __double2uint_ru(double x) =>
        double.IsNaN(x) ? 0x80000000 : (uint)Math.Ceiling(x);

    /// <summary>Converts a double to an unsigned int, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2uint_rd")]
    public static uint __double2uint_rd(double x) =>
        double.IsNaN(x) ? 0x80000000 : (uint)Math.Floor(x);

    /// <summary>Converts a double to a long, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ll_rn")]
    public static long __double2ll_rn(double x) =>
        double.IsNaN(x) ? long.MinValue : (long)Math.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a double to a long, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ll_rz")]
    public static long __double2ll_rz(double x) =>
        double.IsNaN(x) ? long.MinValue : (long)Math.Truncate(x);

    /// <summary>Converts a double to a long, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ll_ru")]
    public static long __double2ll_ru(double x) =>
        double.IsNaN(x) ? long.MinValue : (long)Math.Ceiling(x);

    /// <summary>Converts a double to a long, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ll_rd")]
    public static long __double2ll_rd(double x) =>
        double.IsNaN(x) ? long.MinValue : (long)Math.Floor(x);

    /// <summary>Converts a double to an unsigned long, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ull_rn")]
    public static ulong __double2ull_rn(double x) =>
        double.IsNaN(x) ? 0x8000000000000000 : (ulong)Math.Round(x, MidpointRounding.ToEven);

    /// <summary>Converts a double to an unsigned long, rounding toward zero.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ull_rz")]
    public static ulong __double2ull_rz(double x) =>
        double.IsNaN(x) ? 0x8000000000000000 : (ulong)Math.Truncate(x);

    /// <summary>Converts a double to an unsigned long, rounding up.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ull_ru")]
    public static ulong __double2ull_ru(double x) =>
        double.IsNaN(x) ? 0x8000000000000000 : (ulong)Math.Ceiling(x);

    /// <summary>Converts a double to an unsigned long, rounding down.</summary>
    /// <remarks>
    /// Result: exact. CUDA C++ leaves a value outside the range undefined; here, as in the PTX ISA,
    /// it gives the nearest end of the range, and a NaN gives the value with only the highest bit set.
    /// Source: CUDA Math API, Type Casting Intrinsics; PTX ISA, cvt.
    /// </remarks>
    [CudaName("__double2ull_rd")]
    public static ulong __double2ull_rd(double x) =>
        double.IsNaN(x) ? 0x8000000000000000 : (ulong)Math.Floor(x);

    /// <summary>Converts a double to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_rn")]
    public static float __double2float_rn(double x) =>
        Narrow(x, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a double to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_rz")]
    public static float __double2float_rz(double x) =>
        Narrow(x, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a double to a float, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_ru")]
    public static float __double2float_ru(double x) =>
        Narrow(x, ExactRounding.Mode.Up);

    /// <summary>Converts a double to a float, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__double2float_rd")]
    public static float __double2float_rd(double x) =>
        Narrow(x, ExactRounding.Mode.Down);

    /// <summary>Converts an int to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__int2float_rn")]
    public static float __int2float_rn(int x) =>
        ExactRounding.ToSingle(x < 0, (uint)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an int to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__int2float_rz")]
    public static float __int2float_rz(int x) =>
        ExactRounding.ToSingle(x < 0, (uint)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an int to a float, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__int2float_ru")]
    public static float __int2float_ru(int x) =>
        ExactRounding.ToSingle(x < 0, (uint)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.Up);

    /// <summary>Converts an int to a float, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__int2float_rd")]
    public static float __int2float_rd(int x) =>
        ExactRounding.ToSingle(x < 0, (uint)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.Down);

    /// <summary>Converts an int to a double, which holds every such value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__int2double_rn")]
    public static double __int2double_rn(int x) =>
        x;

    /// <summary>Converts an unsigned int to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__uint2float_rn")]
    public static float __uint2float_rn(uint x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an unsigned int to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__uint2float_rz")]
    public static float __uint2float_rz(uint x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned int to a float, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__uint2float_ru")]
    public static float __uint2float_ru(uint x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned int to a float, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__uint2float_rd")]
    public static float __uint2float_rd(uint x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned int to a double, which holds every such value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Type Casting Intrinsics.
    /// </remarks>
    [CudaName("__uint2double_rn")]
    public static double __uint2double_rn(uint x) =>
        x;

    /// <summary>Converts a long to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2float_rn")]
    public static float __ll2float_rn(long x) =>
        ExactRounding.ToSingle(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a long to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2float_rz")]
    public static float __ll2float_rz(long x) =>
        ExactRounding.ToSingle(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a long to a float, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2float_ru")]
    public static float __ll2float_ru(long x) =>
        ExactRounding.ToSingle(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.Up);

    /// <summary>Converts a long to a float, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2float_rd")]
    public static float __ll2float_rd(long x) =>
        ExactRounding.ToSingle(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.Down);

    /// <summary>Converts a long to a double, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2double_rn")]
    public static double __ll2double_rn(long x) =>
        ExactRounding.ToDouble(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.NearestEven);

    /// <summary>Converts a long to a double, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2double_rz")]
    public static double __ll2double_rz(long x) =>
        ExactRounding.ToDouble(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.TowardZero);

    /// <summary>Converts a long to a double, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2double_ru")]
    public static double __ll2double_ru(long x) =>
        ExactRounding.ToDouble(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.Up);

    /// <summary>Converts a long to a double, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ll2double_rd")]
    public static double __ll2double_rd(long x) =>
        ExactRounding.ToDouble(x < 0, (ulong)(x < 0 ? -x : x), 0, false, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned long to a float, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2float_rn")]
    public static float __ull2float_rn(ulong x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an unsigned long to a float, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2float_rz")]
    public static float __ull2float_rz(ulong x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned long to a float, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2float_ru")]
    public static float __ull2float_ru(ulong x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned long to a float, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2float_rd")]
    public static float __ull2float_rd(ulong x) =>
        ExactRounding.ToSingle(false, x, 0, false, ExactRounding.Mode.Down);

    /// <summary>Converts an unsigned long to a double, rounding to the nearest, ties to even.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2double_rn")]
    public static double __ull2double_rn(ulong x) =>
        ExactRounding.ToDouble(false, x, 0, false, ExactRounding.Mode.NearestEven);

    /// <summary>Converts an unsigned long to a double, rounding toward zero.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2double_rz")]
    public static double __ull2double_rz(ulong x) =>
        ExactRounding.ToDouble(false, x, 0, false, ExactRounding.Mode.TowardZero);

    /// <summary>Converts an unsigned long to a double, rounding up.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2double_ru")]
    public static double __ull2double_ru(ulong x) =>
        ExactRounding.ToDouble(false, x, 0, false, ExactRounding.Mode.Up);

    /// <summary>Converts an unsigned long to a double, rounding down.</summary>
    /// <remarks>
    /// Result: correctly rounded; CUDA's own result can differ from it by up to 0 ulp.
    /// Source: CUDA Math API, Type Casting Intrinsics; IEEE 754.
    /// </remarks>
    [CudaName("__ull2double_rd")]
    public static double __ull2double_rd(ulong x) =>
        ExactRounding.ToDouble(false, x, 0, false, ExactRounding.Mode.Down);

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
