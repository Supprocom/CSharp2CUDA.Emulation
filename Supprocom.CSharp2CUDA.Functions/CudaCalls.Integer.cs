using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Reverses the order of the 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__brev")]
    public static uint __brev(uint x) =>
        ReverseBits(x);

    /// <summary>Reverses the order of the 64 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__brevll")]
    public static ulong __brevll(ulong x) =>
        ((ulong)ReverseBits((uint)x) << 32) | ReverseBits((uint)(x >> 32));

    /// <summary>Picks four of the eight bytes of y and x, one for each of the four selectors in s.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__byte_perm")]
    public static uint __byte_perm(uint x, uint y, uint s)
    {
        var bytes = ((ulong)y << 32) | x;
        uint result = 0;
        for (var i = 0; i < sizeof(uint); i++)
        {
            var selector = (int)((s >> (4 * i)) & 7);
            result |= (uint)(byte)(bytes >> (8 * selector)) << (8 * i);
        }

        return result;
    }

    /// <summary>Counts the zero bits above the highest one bit, 32 for zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__clz")]
    public static int __clz(int x) =>
        BitOperations.LeadingZeroCount((uint)x);

    /// <summary>Counts the zero bits above the highest one bit, 64 for zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__clzll")]
    public static int __clzll(long x) =>
        BitOperations.LeadingZeroCount((ulong)x);

    /// <summary>Gives the position of the lowest one bit, counted from 1, and 0 for zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__ffs")]
    public static int __ffs(int x) =>
        x == 0 ? 0 : BitOperations.TrailingZeroCount(x) + 1;

    /// <summary>Gives the position of the lowest one bit, counted from 1, and 0 for zero.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__ffsll")]
    public static int __ffsll(long x) =>
        x == 0 ? 0 : BitOperations.TrailingZeroCount(x) + 1;

    /// <summary>Gives the position of the offset-th one bit of mask, searching from bit base upwards or, for a negative offset, downwards.</summary>
    /// <remarks>
    /// Result: exact. CUDA leaves a base above 31 undefined.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, fns.
    /// </remarks>
    [CudaName("__fns")]
    public static uint __fns(uint mask, uint @base, int offset)
    {
        const uint notFound = 0xFFFFFFFF;
        if (offset == 0)
        {
            return (mask & (1U << (int)@base)) != 0 ? @base : notFound;
        }

        var step = offset > 0 ? 1 : -1;
        var remaining = Math.Abs((long)offset);
        for (var position = (long)@base; position is >= 0 and < 32; position += step)
        {
            if ((mask & (1U << (int)position)) != 0 && --remaining == 0)
            {
                return (uint)position;
            }
        }

        return notFound;
    }

    /// <summary>Shifts hi:lo left by the low five bits of shift and gives the upper 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__funnelshift_l")]
    public static uint __funnelshift_l(uint lo, uint hi, uint shift) =>
        (uint)((Concatenate(hi, lo) << (int)(shift & 31)) >> 32);

    /// <summary>Shifts hi:lo left by shift, at most 32, and gives the upper 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__funnelshift_lc")]
    public static uint __funnelshift_lc(uint lo, uint hi, uint shift) =>
        (uint)((Concatenate(hi, lo) << (int)Math.Min(shift, sizeof(uint) * 8)) >> 32);

    /// <summary>Shifts hi:lo right by the low five bits of shift and gives the lower 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__funnelshift_r")]
    public static uint __funnelshift_r(uint lo, uint hi, uint shift) =>
        (uint)(Concatenate(hi, lo) >> (int)(shift & 31));

    /// <summary>Shifts hi:lo right by shift, at most 32, and gives the lower 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__funnelshift_rc")]
    public static uint __funnelshift_rc(uint lo, uint hi, uint shift) =>
        (uint)(Concatenate(hi, lo) >> (int)Math.Min(shift, sizeof(uint) * 8));

    /// <summary>Gives (x + y) &gt;&gt; 1 of the exact sum.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__hadd")]
    public static int __hadd(int x, int y) =>
        (int)(((long)x + y) >> 1);

    /// <summary>Gives (x + y + 1) &gt;&gt; 1 of the exact sum.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__rhadd")]
    public static int __rhadd(int x, int y) =>
        (int)(((long)x + y + 1) >> 1);

    /// <summary>Gives (x + y) &gt;&gt; 1 of the exact sum.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__uhadd")]
    public static uint __uhadd(uint x, uint y) =>
        (uint)(((ulong)x + y) >> 1);

    /// <summary>Gives (x + y + 1) &gt;&gt; 1 of the exact sum.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__urhadd")]
    public static uint __urhadd(uint x, uint y) =>
        (uint)(((ulong)x + y + 1) >> 1);

    /// <summary>Gives the low 32 bits of the product of the signed 24-bit integers in the low bits of x and y.</summary>
    /// <remarks>
    /// Result: exact. CUDA's page doesn't say how bit 23 is read; it is taken as the sign here, from the
    /// PTX ISA's example mul24.lo.s32, "low 32-bits of 24x24-bit signed multiply".
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, mul24.
    /// </remarks>
    [CudaName("__mul24")]
    public static int __mul24(int x, int y) =>
        (int)((long)((x << 8) >> 8) * ((y << 8) >> 8));

    /// <summary>Gives the low 32 bits of the product of the low 24 bits of x and y.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__umul24")]
    public static uint __umul24(uint x, uint y) =>
        (x & (uint.MaxValue >> 8)) * (y & (uint.MaxValue >> 8));

    /// <summary>Gives the upper 32 bits of the 64-bit product.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__mulhi")]
    public static int __mulhi(int x, int y) =>
        (int)(((long)x * y) >> 32);

    /// <summary>Gives the upper 32 bits of the 64-bit product.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__umulhi")]
    public static uint __umulhi(uint x, uint y) =>
        (uint)(((ulong)x * y) >> 32);

    /// <summary>Gives the upper 64 bits of the 128-bit product.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__mul64hi")]
    public static long __mul64hi(long x, long y) =>
        Math.BigMul(x, y, out _);

    /// <summary>Gives the upper 64 bits of the 128-bit product.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__umul64hi")]
    public static ulong __umul64hi(ulong x, ulong y) =>
        Math.BigMul(x, y, out _);

    /// <summary>Counts the one bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__popc")]
    public static int __popc(uint x) =>
        BitOperations.PopCount(x);

    /// <summary>Counts the one bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__popcll")]
    public static int __popcll(ulong x) =>
        BitOperations.PopCount(x);

    /// <summary>Gives |x - y| + z, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, sad.
    /// </remarks>
    [CudaName("__sad")]
    public static uint __sad(int x, int y, uint z) =>
        z + (uint)(x < y ? y - x : x - y);

    /// <summary>Gives |x - y| + z, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, sad.
    /// </remarks>
    [CudaName("__usad")]
    public static uint __usad(uint x, uint y, uint z) =>
        z + (x < y ? y - x : x - y);

    /// <summary>Adds to c the products of the two signed halves of srcA with the two signed bytes in the lower half of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_lo")]
    public static int __dp2a_lo(int srcA, int srcB, int c) =>
        c + ((short)srcA * (sbyte)srcB) + ((short)(srcA >> 16) * (sbyte)(srcB >> 8));

    /// <summary>Adds to c the products of the two unsigned halves of srcA with the two unsigned bytes in the lower half of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_lo")]
    public static uint __dp2a_lo(uint srcA, uint srcB, uint c) =>
        c + (uint)((ushort)srcA * (byte)srcB) + (uint)((ushort)(srcA >> 16) * (byte)(srcB >> 8));

    /// <summary>Adds to c the products of the two signed halves of srcA with the two signed bytes in the upper half of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_hi")]
    public static int __dp2a_hi(int srcA, int srcB, int c) =>
        c + ((short)srcA * (sbyte)(srcB >> 16)) + ((short)(srcA >> 16) * (sbyte)(srcB >> 24));

    /// <summary>Adds to c the products of the two unsigned halves of srcA with the two unsigned bytes in the upper half of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_hi")]
    public static uint __dp2a_hi(uint srcA, uint srcB, uint c) =>
        c + (uint)((ushort)srcA * (byte)(srcB >> 16)) + (uint)((ushort)(srcA >> 16) * (byte)(srcB >> 24));

    /// <summary>Adds to c the four products of the signed bytes of srcA and srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp4a.
    /// </remarks>
    [CudaName("__dp4a")]
    public static int __dp4a(int srcA, int srcB, int c) =>
        c + ((sbyte)srcA * (sbyte)srcB) + ((sbyte)(srcA >> 8) * (sbyte)(srcB >> 8))
        + ((sbyte)(srcA >> 16) * (sbyte)(srcB >> 16)) + ((sbyte)(srcA >> 24) * (sbyte)(srcB >> 24));

    /// <summary>Adds to c the four products of the unsigned bytes of srcA and srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp4a.
    /// </remarks>
    [CudaName("__dp4a")]
    public static uint __dp4a(uint srcA, uint srcB, uint c) =>
        c + (uint)((byte)srcA * (byte)srcB) + (uint)((byte)(srcA >> 8) * (byte)(srcB >> 8))
        + (uint)((byte)(srcA >> 16) * (byte)(srcB >> 16)) + (uint)((byte)(srcA >> 24) * (byte)(srcB >> 24));

    /// <summary>Adds to c the products of the two signed members of srcA with members x and y of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_lo")]
    public static int __dp2a_lo(short2 srcA, char4 srcB, int c) =>
        c + (srcA.x * srcB.x) + (srcA.y * srcB.y);

    /// <summary>Adds to c the products of the two unsigned members of srcA with members x and y of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_lo")]
    public static uint __dp2a_lo(ushort2 srcA, uchar4 srcB, uint c) =>
        c + (uint)(srcA.x * srcB.x) + (uint)(srcA.y * srcB.y);

    /// <summary>Adds to c the products of the two signed members of srcA with members z and w of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_hi")]
    public static int __dp2a_hi(short2 srcA, char4 srcB, int c) =>
        c + (srcA.x * srcB.z) + (srcA.y * srcB.w);

    /// <summary>Adds to c the products of the two unsigned members of srcA with members z and w of srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp2a.
    /// </remarks>
    [CudaName("__dp2a_hi")]
    public static uint __dp2a_hi(ushort2 srcA, uchar4 srcB, uint c) =>
        c + (uint)(srcA.x * srcB.z) + (uint)(srcA.y * srcB.w);

    /// <summary>Adds to c the four products of the signed members of srcA and srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp4a.
    /// </remarks>
    [CudaName("__dp4a")]
    public static int __dp4a(char4 srcA, char4 srcB, int c) =>
        c + (srcA.x * srcB.x) + (srcA.y * srcB.y)
        + (srcA.z * srcB.z) + (srcA.w * srcB.w);

    /// <summary>Adds to c the four products of the unsigned members of srcA and srcB, wrapped to 32 bits.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics; PTX ISA, dp4a.
    /// </remarks>
    [CudaName("__dp4a")]
    public static uint __dp4a(uchar4 srcA, uchar4 srcB, uint c) =>
        c + (uint)(srcA.x * srcB.x) + (uint)(srcA.y * srcB.y)
        + (uint)(srcA.z * srcB.z) + (uint)(srcA.w * srcB.w);

    /// <summary>Reverses the order of the bytes of a 16-bit integer.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__nv_bswap16")]
    public static ushort __nv_bswap16(ushort x) =>
        BinaryPrimitives.ReverseEndianness(x);

    /// <summary>Reverses the order of the bytes of a 32-bit integer.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__nv_bswap32")]
    public static uint __nv_bswap32(uint x) =>
        BinaryPrimitives.ReverseEndianness(x);

    /// <summary>Reverses the order of the bytes of a 64-bit integer.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Intrinsics.
    /// </remarks>
    [CudaName("__nv_bswap64")]
    public static ulong __nv_bswap64(ulong x) =>
        BinaryPrimitives.ReverseEndianness(x);

    /// <summary>Gives the absolute value.</summary>
    /// <remarks>
    /// Result: exact. CUDA leaves the most negative value undefined.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("abs")]
    public static int abs(int a) =>
        a < 0 ? -a : a;

    /// <summary>Gives the absolute value.</summary>
    /// <remarks>
    /// Result: exact. CUDA leaves the most negative value undefined.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("abs")]
    public static long abs(long a) =>
        a < 0 ? -a : a;

    /// <summary>Gives the absolute value.</summary>
    /// <remarks>
    /// Result: exact. CUDA leaves the most negative value undefined.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("llabs")]
    public static long llabs(long a) =>
        a < 0 ? -a : a;

    /// <summary>Gives the absolute value.</summary>
    /// <remarks>
    /// Result: exact. CUDA leaves the most negative value undefined. Uses CLong for C's platform-sized long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("abs")]
    public static CLong abs(CLong a)
    {
        var magnitude = a.Value < 0 ? -a.Value : a.Value;
        return OperatingSystem.IsWindows() ? new CLong((int)magnitude) : new CLong(magnitude);
    }

    /// <summary>Gives the absolute value.</summary>
    /// <remarks>
    /// Result: exact. CUDA leaves the most negative value undefined. Uses CLong for C's platform-sized long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("labs")]
    public static CLong labs(CLong a) =>
        abs(a);

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static int min(int a, int b) =>
        a < b ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static uint min(uint a, uint b) =>
        a < b ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static long min(long a, long b) =>
        a < b ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static ulong min(ulong a, ulong b) =>
        a < b ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("umin")]
    public static uint umin(uint a, uint b) =>
        a < b ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("llmin")]
    public static long llmin(long a, long b) =>
        a < b ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("ullmin")]
    public static ulong ullmin(ulong a, ulong b) =>
        a < b ? a : b;

    /// <summary>Converts the signed value to unsigned, as C does, and gives the smaller of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static uint min(int a, uint b) =>
        min((uint)a, b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the smaller of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static uint min(uint a, int b) =>
        min(a, (uint)b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the smaller of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static ulong min(long a, ulong b) =>
        min((ulong)a, b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the smaller of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static ulong min(ulong a, long b) =>
        min(a, (ulong)b);

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact. Uses CLong for C's platform-sized long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static CLong min(CLong a, CLong b) =>
        a.Value < b.Value ? a : b;

    /// <summary>Gives the smaller of the two values.</summary>
    /// <remarks>
    /// Result: exact. Uses CULong for C's platform-sized unsigned long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static CULong min(CULong a, CULong b) =>
        a.Value < b.Value ? a : b;

    /// <summary>Converts the signed value to unsigned, as C does, and gives the smaller of the two.</summary>
    /// <remarks>
    /// Result: exact. Uses CLong and CULong for C's platform-sized long and unsigned long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static CULong min(CLong a, CULong b) =>
        min(ToUnsigned(a), b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the smaller of the two.</summary>
    /// <remarks>
    /// Result: exact. Uses CLong and CULong for C's platform-sized long and unsigned long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("min")]
    public static CULong min(CULong a, CLong b) =>
        min(a, ToUnsigned(b));

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static int max(int a, int b) =>
        a > b ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static uint max(uint a, uint b) =>
        a > b ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static long max(long a, long b) =>
        a > b ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static ulong max(ulong a, ulong b) =>
        a > b ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("umax")]
    public static uint umax(uint a, uint b) =>
        a > b ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("llmax")]
    public static long llmax(long a, long b) =>
        a > b ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("ullmax")]
    public static ulong ullmax(ulong a, ulong b) =>
        a > b ? a : b;

    /// <summary>Converts the signed value to unsigned, as C does, and gives the larger of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static uint max(int a, uint b) =>
        max((uint)a, b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the larger of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static uint max(uint a, int b) =>
        max(a, (uint)b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the larger of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static ulong max(long a, ulong b) =>
        max((ulong)a, b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the larger of the two.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static ulong max(ulong a, long b) =>
        max(a, (ulong)b);

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact. Uses CLong for C's platform-sized long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static CLong max(CLong a, CLong b) =>
        a.Value > b.Value ? a : b;

    /// <summary>Gives the larger of the two values.</summary>
    /// <remarks>
    /// Result: exact. Uses CULong for C's platform-sized unsigned long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static CULong max(CULong a, CULong b) =>
        a.Value > b.Value ? a : b;

    /// <summary>Converts the signed value to unsigned, as C does, and gives the larger of the two.</summary>
    /// <remarks>
    /// Result: exact. Uses CLong and CULong for C's platform-sized long and unsigned long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static CULong max(CLong a, CULong b) =>
        max(ToUnsigned(a), b);

    /// <summary>Converts the signed value to unsigned, as C does, and gives the larger of the two.</summary>
    /// <remarks>
    /// Result: exact. Uses CLong and CULong for C's platform-sized long and unsigned long.
    /// Source: CUDA Math API, Integer Mathematical Functions.
    /// </remarks>
    [CudaName("max")]
    public static CULong max(CULong a, CLong b) =>
        max(a, ToUnsigned(b));

    private static CULong ToUnsigned(CLong a) =>
        OperatingSystem.IsWindows() ? new CULong((uint)a.Value) : new CULong((nuint)a.Value);

    private static ulong Concatenate(uint hi, uint lo) => ((ulong)hi << 32) | lo;

    private static uint ReverseBits(uint x)
    {
        x = ((x & 0x55555555) << 1) | ((x >> 1) & 0x55555555);
        x = ((x & 0x33333333) << 2) | ((x >> 2) & 0x33333333);
        x = ((x & 0x0F0F0F0F) << 4) | ((x >> 4) & 0x0F0F0F0F);
        return BinaryPrimitives.ReverseEndianness(x);
    }
}
