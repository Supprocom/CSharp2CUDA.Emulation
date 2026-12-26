using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.char1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_char1")]
    public static char1 make_char1(sbyte x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.char2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_char2")]
    public static char2 make_char2(sbyte x, sbyte y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.char3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_char3")]
    public static char3 make_char3(sbyte x, sbyte y, sbyte z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.char4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_char4")]
    public static char4 make_char4(sbyte x, sbyte y, sbyte z, sbyte w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uchar1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uchar1")]
    public static uchar1 make_uchar1(byte x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uchar2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uchar2")]
    public static uchar2 make_uchar2(byte x, byte y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uchar3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uchar3")]
    public static uchar3 make_uchar3(byte x, byte y, byte z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uchar4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uchar4")]
    public static uchar4 make_uchar4(byte x, byte y, byte z, byte w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.short1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_short1")]
    public static short1 make_short1(short x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.short2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_short2")]
    public static short2 make_short2(short x, short y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.short3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_short3")]
    public static short3 make_short3(short x, short y, short z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.short4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_short4")]
    public static short4 make_short4(short x, short y, short z, short w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ushort1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ushort1")]
    public static ushort1 make_ushort1(ushort x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ushort2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ushort2")]
    public static ushort2 make_ushort2(ushort x, ushort y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ushort3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ushort3")]
    public static ushort3 make_ushort3(ushort x, ushort y, ushort z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ushort4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ushort4")]
    public static ushort4 make_ushort4(ushort x, ushort y, ushort z, ushort w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.int1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_int1")]
    public static int1 make_int1(int x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.int2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_int2")]
    public static int2 make_int2(int x, int y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.int3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_int3")]
    public static int3 make_int3(int x, int y, int z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.int4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_int4")]
    public static int4 make_int4(int x, int y, int z, int w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uint1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uint1")]
    public static uint1 make_uint1(uint x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uint2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uint2")]
    public static uint2 make_uint2(uint x, uint y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uint3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uint3")]
    public static uint3 make_uint3(uint x, uint y, uint z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.uint4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_uint4")]
    public static uint4 make_uint4(uint x, uint y, uint z, uint w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.longlong1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_longlong1")]
    public static longlong1 make_longlong1(long x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.longlong2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_longlong2")]
    public static longlong2 make_longlong2(long x, long y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.longlong3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_longlong3")]
    public static longlong3 make_longlong3(long x, long y, long z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.longlong4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_longlong4")]
    public static longlong4 make_longlong4(long x, long y, long z, long w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulonglong1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulonglong1")]
    public static ulonglong1 make_ulonglong1(ulong x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulonglong2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulonglong2")]
    public static ulonglong2 make_ulonglong2(ulong x, ulong y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulonglong3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulonglong3")]
    public static ulonglong3 make_ulonglong3(ulong x, ulong y, ulong z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulonglong4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulonglong4")]
    public static ulonglong4 make_ulonglong4(ulong x, ulong y, ulong z, ulong w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.float1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_float1")]
    public static float1 make_float1(float x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.float2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_float2")]
    public static float2 make_float2(float x, float y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.float3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_float3")]
    public static float3 make_float3(float x, float y, float z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.float4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_float4")]
    public static float4 make_float4(float x, float y, float z, float w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.double1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_double1")]
    public static double1 make_double1(double x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.double2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_double2")]
    public static double2 make_double2(double x, double y) => new() { x = x, y = y };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.double3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_double3")]
    public static double3 make_double3(double x, double y, double z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.double4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_double4")]
    public static double4 make_double4(double x, double y, double z, double w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.long1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_long1")]
    public static long1 make_long1(CLong x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.long2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_long2")]
    public static long2 make_long2(CLong x, CLong y)
    {
        var result = default(long2);
        result.x = x;
        result.y = y;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.long3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_long3")]
    public static long3 make_long3(CLong x, CLong y, CLong z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.long4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_long4")]
    public static long4 make_long4(CLong x, CLong y, CLong z, CLong w)
    {
        var result = default(long4);
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulong1"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulong1")]
    public static ulong1 make_ulong1(CULong x) => new() { x = x };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulong2"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulong2")]
    public static ulong2 make_ulong2(CULong x, CULong y)
    {
        var result = default(ulong2);
        result.x = x;
        result.y = y;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulong3"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulong3")]
    public static ulong3 make_ulong3(CULong x, CULong y, CULong z) => new() { x = x, y = y, z = z };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulong4"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulong4")]
    public static ulong4 make_ulong4(CULong x, CULong y, CULong z, CULong w)
    {
        var result = default(ulong4);
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.long4_16a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_long4_16a")]
    public static long4_16a make_long4_16a(CLong x, CLong y, CLong z, CLong w)
    {
        var result = default(long4_16a);
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulong4_16a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulong4_16a")]
    public static ulong4_16a make_ulong4_16a(CULong x, CULong y, CULong z, CULong w)
    {
        var result = default(ulong4_16a);
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.long4_32a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_long4_32a")]
    public static long4_32a make_long4_32a(CLong x, CLong y, CLong z, CLong w)
    {
        var result = default(long4_32a);
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulong4_32a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulong4_32a")]
    public static ulong4_32a make_ulong4_32a(CULong x, CULong y, CULong z, CULong w)
    {
        var result = default(ulong4_32a);
        result.x = x;
        result.y = y;
        result.z = z;
        result.w = w;
        return result;
    }

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.longlong4_16a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_longlong4_16a")]
    public static longlong4_16a make_longlong4_16a(long x, long y, long z, long w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulonglong4_16a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulonglong4_16a")]
    public static ulonglong4_16a make_ulonglong4_16a(ulong x, ulong y, ulong z, ulong w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.double4_16a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_double4_16a")]
    public static double4_16a make_double4_16a(double x, double y, double z, double w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.longlong4_32a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_longlong4_32a")]
    public static longlong4_32a make_longlong4_32a(long x, long y, long z, long w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.ulonglong4_32a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_ulonglong4_32a")]
    public static ulonglong4_32a make_ulonglong4_32a(ulong x, ulong y, ulong z, ulong w) => new() { x = x, y = y, z = z, w = w };

    /// <summary>Makes a <see cref="global::Supprocom.CSharp2CUDA.Functions.double4_32a"/> from its components.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Types".</para>
    /// </remarks>
    [CudaName("make_double4_32a")]
    public static double4_32a make_double4_32a(double x, double y, double z, double w) => new() { x = x, y = y, z = z, w = w };
}
