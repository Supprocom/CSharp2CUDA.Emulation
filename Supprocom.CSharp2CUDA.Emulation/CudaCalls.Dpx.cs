namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    /// <summary>Gives the largest of three of the signed integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax3_s32")]
    public static int __vimax3_s32(int a, int b, int c) =>
        Math.Max(Math.Max(a, b), c);

    /// <summary>Gives the largest of three of the unsigned integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax3_u32")]
    public static uint __vimax3_u32(uint a, uint b, uint c) =>
        Math.Max(Math.Max(a, b), c);

    /// <summary>Gives the largest of three of the signed halves, each half by itself,.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax3_s16x2")]
    public static uint __vimax3_s16x2(uint a, uint b, uint c) =>
        Join(Math.Max(Math.Max((short)a, (short)b), (short)c), Math.Max(Math.Max((short)(a >> 16), (short)(b >> 16)), (short)(c >> 16)));

    /// <summary>Gives the largest of three of the unsigned halves, each half by itself,.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax3_u16x2")]
    public static uint __vimax3_u16x2(uint a, uint b, uint c) =>
        Join(Math.Max(Math.Max((ushort)a, (ushort)b), (ushort)c), Math.Max(Math.Max((ushort)(a >> 16), (ushort)(b >> 16)), (ushort)(c >> 16)));

    /// <summary>Gives the largest of three of the signed integers or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax3_s32_relu")]
    public static int __vimax3_s32_relu(int a, int b, int c) =>
        Math.Max(Math.Max(Math.Max(a, b), c), (int)0);

    /// <summary>Gives the largest of two of the signed integers or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax_s32_relu")]
    public static int __vimax_s32_relu(int a, int b) =>
        Math.Max(Math.Max(a, b), (int)0);

    /// <summary>Gives the largest of three of the signed halves, each half by itself, or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax3_s16x2_relu")]
    public static uint __vimax3_s16x2_relu(uint a, uint b, uint c) =>
        Join(Math.Max(Math.Max(Math.Max((short)a, (short)b), (short)c), (short)0), Math.Max(Math.Max(Math.Max((short)(a >> 16), (short)(b >> 16)), (short)(c >> 16)), (short)0));

    /// <summary>Gives the largest of two of the signed halves, each half by itself, or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimax_s16x2_relu")]
    public static uint __vimax_s16x2_relu(uint a, uint b) =>
        Join(Math.Max(Math.Max((short)a, (short)b), (short)0), Math.Max(Math.Max((short)(a >> 16), (short)(b >> 16)), (short)0));

    /// <summary>Adds a and b, wrapping, and gives the largest of the sum and c, for the signed integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmax_s32")]
    public static int __viaddmax_s32(int a, int b, int c) =>
        Math.Max(a + b, c);

    /// <summary>Adds a and b, wrapping, and gives the largest of the sum and c, for the unsigned integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmax_u32")]
    public static uint __viaddmax_u32(uint a, uint b, uint c) =>
        Math.Max(a + b, c);

    /// <summary>Adds a and b, wrapping, and gives the largest of the sum and c, for the signed halves, each half by itself.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmax_s16x2")]
    public static uint __viaddmax_s16x2(uint a, uint b, uint c) =>
        Join(Math.Max((short)((short)a + (short)b), (short)c), Math.Max((short)((short)(a >> 16) + (short)(b >> 16)), (short)(c >> 16)));

    /// <summary>Adds a and b, wrapping, and gives the largest of the sum and c, for the unsigned halves, each half by itself.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmax_u16x2")]
    public static uint __viaddmax_u16x2(uint a, uint b, uint c) =>
        Join(Math.Max((ushort)((ushort)a + (ushort)b), (ushort)c), Math.Max((ushort)((ushort)(a >> 16) + (ushort)(b >> 16)), (ushort)(c >> 16)));

    /// <summary>Adds a and b, wrapping, takes the largest of the sum and c, and gives 0 if that is below 0, for the signed integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmax_s32_relu")]
    public static int __viaddmax_s32_relu(int a, int b, int c) =>
        Math.Max(Math.Max(a + b, c), 0);

    /// <summary>Adds a and b, wrapping, takes the largest of the sum and c, and gives 0 if that is below 0, for the signed halves, each half by itself.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmax_s16x2_relu")]
    public static uint __viaddmax_s16x2_relu(uint a, uint b, uint c) =>
        Join(Math.Max(Math.Max((short)((short)a + (short)b), (short)c), (short)0), Math.Max(Math.Max((short)((short)(a >> 16) + (short)(b >> 16)), (short)(c >> 16)), (short)0));

    /// <summary>Gives the largest of two signed integers and sets pred to a &gt;= b.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmax_s32")]
    public static int __vibmax_s32(int a, int b, out bool pred)
    {
        pred = a >= b;
        return Math.Max(a, b);
    }

    /// <summary>Gives the largest of two unsigned integers and sets pred to a &gt;= b.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmax_u32")]
    public static uint __vibmax_u32(uint a, uint b, out bool pred)
    {
        pred = a >= b;
        return Math.Max(a, b);
    }

    /// <summary>Gives the largest of the signed halves, each half by itself, and sets pred_hi and pred_lo to a &gt;= b of the upper and the lower halves.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmax_s16x2")]
    public static uint __vibmax_s16x2(uint a, uint b, out bool pred_hi, out bool pred_lo)
    {
        pred_hi = (short)(a >> 16) >= (short)(b >> 16);
        pred_lo = (short)a >= (short)b;
        return Join(Math.Max((short)a, (short)b), Math.Max((short)(a >> 16), (short)(b >> 16)));
    }

    /// <summary>Gives the largest of the unsigned halves, each half by itself, and sets pred_hi and pred_lo to a &gt;= b of the upper and the lower halves.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmax_u16x2")]
    public static uint __vibmax_u16x2(uint a, uint b, out bool pred_hi, out bool pred_lo)
    {
        pred_hi = (ushort)(a >> 16) >= (ushort)(b >> 16);
        pred_lo = (ushort)a >= (ushort)b;
        return Join(Math.Max((ushort)a, (ushort)b), Math.Max((ushort)(a >> 16), (ushort)(b >> 16)));
    }

    /// <summary>Gives the smallest of three of the signed integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin3_s32")]
    public static int __vimin3_s32(int a, int b, int c) =>
        Math.Min(Math.Min(a, b), c);

    /// <summary>Gives the smallest of three of the unsigned integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin3_u32")]
    public static uint __vimin3_u32(uint a, uint b, uint c) =>
        Math.Min(Math.Min(a, b), c);

    /// <summary>Gives the smallest of three of the signed halves, each half by itself,.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin3_s16x2")]
    public static uint __vimin3_s16x2(uint a, uint b, uint c) =>
        Join(Math.Min(Math.Min((short)a, (short)b), (short)c), Math.Min(Math.Min((short)(a >> 16), (short)(b >> 16)), (short)(c >> 16)));

    /// <summary>Gives the smallest of three of the unsigned halves, each half by itself,.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin3_u16x2")]
    public static uint __vimin3_u16x2(uint a, uint b, uint c) =>
        Join(Math.Min(Math.Min((ushort)a, (ushort)b), (ushort)c), Math.Min(Math.Min((ushort)(a >> 16), (ushort)(b >> 16)), (ushort)(c >> 16)));

    /// <summary>Gives the smallest of three of the signed integers or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin3_s32_relu")]
    public static int __vimin3_s32_relu(int a, int b, int c) =>
        Math.Max(Math.Min(Math.Min(a, b), c), (int)0);

    /// <summary>Gives the smallest of two of the signed integers or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin_s32_relu")]
    public static int __vimin_s32_relu(int a, int b) =>
        Math.Max(Math.Min(a, b), (int)0);

    /// <summary>Gives the smallest of three of the signed halves, each half by itself, or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin3_s16x2_relu")]
    public static uint __vimin3_s16x2_relu(uint a, uint b, uint c) =>
        Join(Math.Max(Math.Min(Math.Min((short)a, (short)b), (short)c), (short)0), Math.Max(Math.Min(Math.Min((short)(a >> 16), (short)(b >> 16)), (short)(c >> 16)), (short)0));

    /// <summary>Gives the smallest of two of the signed halves, each half by itself, or 0 if that is below 0.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vimin_s16x2_relu")]
    public static uint __vimin_s16x2_relu(uint a, uint b) =>
        Join(Math.Max(Math.Min((short)a, (short)b), (short)0), Math.Max(Math.Min((short)(a >> 16), (short)(b >> 16)), (short)0));

    /// <summary>Adds a and b, wrapping, and gives the smallest of the sum and c, for the signed integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmin_s32")]
    public static int __viaddmin_s32(int a, int b, int c) =>
        Math.Min(a + b, c);

    /// <summary>Adds a and b, wrapping, and gives the smallest of the sum and c, for the unsigned integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmin_u32")]
    public static uint __viaddmin_u32(uint a, uint b, uint c) =>
        Math.Min(a + b, c);

    /// <summary>Adds a and b, wrapping, and gives the smallest of the sum and c, for the signed halves, each half by itself.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmin_s16x2")]
    public static uint __viaddmin_s16x2(uint a, uint b, uint c) =>
        Join(Math.Min((short)((short)a + (short)b), (short)c), Math.Min((short)((short)(a >> 16) + (short)(b >> 16)), (short)(c >> 16)));

    /// <summary>Adds a and b, wrapping, and gives the smallest of the sum and c, for the unsigned halves, each half by itself.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmin_u16x2")]
    public static uint __viaddmin_u16x2(uint a, uint b, uint c) =>
        Join(Math.Min((ushort)((ushort)a + (ushort)b), (ushort)c), Math.Min((ushort)((ushort)(a >> 16) + (ushort)(b >> 16)), (ushort)(c >> 16)));

    /// <summary>Adds a and b, wrapping, takes the smallest of the sum and c, and gives 0 if that is below 0, for the signed integers.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmin_s32_relu")]
    public static int __viaddmin_s32_relu(int a, int b, int c) =>
        Math.Max(Math.Min(a + b, c), 0);

    /// <summary>Adds a and b, wrapping, takes the smallest of the sum and c, and gives 0 if that is below 0, for the signed halves, each half by itself.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__viaddmin_s16x2_relu")]
    public static uint __viaddmin_s16x2_relu(uint a, uint b, uint c) =>
        Join(Math.Max(Math.Min((short)((short)a + (short)b), (short)c), (short)0), Math.Max(Math.Min((short)((short)(a >> 16) + (short)(b >> 16)), (short)(c >> 16)), (short)0));

    /// <summary>Gives the smallest of two signed integers and sets pred to a &lt;= b.</summary>
    /// <remarks>
    /// Result: exact.
    /// The Programming Guide's example of __vibmin_u32(9, 6) calls pred true, against the Math API's a &lt;= b,
    /// which is followed here.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmin_s32")]
    public static int __vibmin_s32(int a, int b, out bool pred)
    {
        pred = a <= b;
        return Math.Min(a, b);
    }

    /// <summary>Gives the smallest of two unsigned integers and sets pred to a &lt;= b.</summary>
    /// <remarks>
    /// Result: exact.
    /// The Programming Guide's example of __vibmin_u32(9, 6) calls pred true, against the Math API's a &lt;= b,
    /// which is followed here.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmin_u32")]
    public static uint __vibmin_u32(uint a, uint b, out bool pred)
    {
        pred = a <= b;
        return Math.Min(a, b);
    }

    /// <summary>Gives the smallest of the signed halves, each half by itself, and sets pred_hi and pred_lo to a &lt;= b of the upper and the lower halves.</summary>
    /// <remarks>
    /// Result: exact.
    /// The Programming Guide's example of __vibmin_u32(9, 6) calls pred true, against the Math API's a &lt;= b,
    /// which is followed here.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmin_s16x2")]
    public static uint __vibmin_s16x2(uint a, uint b, out bool pred_hi, out bool pred_lo)
    {
        pred_hi = (short)(a >> 16) <= (short)(b >> 16);
        pred_lo = (short)a <= (short)b;
        return Join(Math.Min((short)a, (short)b), Math.Min((short)(a >> 16), (short)(b >> 16)));
    }

    /// <summary>Gives the smallest of the unsigned halves, each half by itself, and sets pred_hi and pred_lo to a &lt;= b of the upper and the lower halves.</summary>
    /// <remarks>
    /// Result: exact.
    /// The Programming Guide's example of __vibmin_u32(9, 6) calls pred true, against the Math API's a &lt;= b,
    /// which is followed here.
    /// Source: CUDA Math API, SIMD Intrinsics; CUDA C++ Programming Guide, Dynamic Programming eXtension.
    /// </remarks>
    [CudaName("__vibmin_u16x2")]
    public static uint __vibmin_u16x2(uint a, uint b, out bool pred_hi, out bool pred_lo)
    {
        pred_hi = (ushort)(a >> 16) <= (ushort)(b >> 16);
        pred_lo = (ushort)a <= (ushort)b;
        return Join(Math.Min((ushort)a, (ushort)b), Math.Min((ushort)(a >> 16), (ushort)(b >> 16)));
    }

    private static uint Join(int low, int high) => (ushort)low | ((uint)high << 16);
}
