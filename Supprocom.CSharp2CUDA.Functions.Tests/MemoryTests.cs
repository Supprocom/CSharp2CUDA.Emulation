using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class MemoryTests
{
    private delegate void Store<T>(ref T address, T value);

    private delegate T Load<T>(ref T address);

    private readonly record struct OwnStruct(int Value);

    [Fact]
    public void EveryAcceptedScalarRoundTripsThroughAllTen()
    {
        AllTen(true, false);
        AllTen((sbyte)-11, (sbyte)22);
        AllTen((byte)200, (byte)17);
        AllTen((short)-300, (short)456);
        AllTen((ushort)40000, (ushort)123);
        AllTen(-42, 99);
        AllTen(3000000000u, 7u);
        AllTen(-9876543210L, 1234567890L);
        AllTen(ulong.MaxValue, 123UL);
        AllTen(-1.5f, float.Epsilon);
        AllTen(-2.5, double.Epsilon);
        AllTen(new CLong(-123456), new CLong(654321));
        AllTen(new CULong(3000000000u), new CULong(42u));
        AllTen(Half.One, Half.Epsilon);
        AllTen(new Half2(Half.One, Half.Epsilon), new Half2(Half.NegativeZero, Half.MaxValue));
        AllTen((BFloat16)1, (BFloat16)2);
        AllTen(new BFloat16x2((BFloat16)1, (BFloat16)2), new BFloat16x2((BFloat16)3, (BFloat16)4));
    }

    [Fact]
    public void EveryAcceptedVectorRoundTripsThroughAllTen()
    {
        AllTen(make_char1(-11), make_char1(22));
        AllTen(make_char2(-11, 22), make_char2(33, -44));
        AllTen(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8));
        AllTen(make_uchar1(200), make_uchar1(17));
        AllTen(make_uchar2(10, 200), make_uchar2(250, 3));
        AllTen(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6));
        AllTen(make_short1(-300), make_short1(456));
        AllTen(make_short2(-300, 456), make_short2(789, -101));
        AllTen(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7));
        AllTen(make_ushort1(40000), make_ushort1(123));
        AllTen(make_ushort2(40000, 123), make_ushort2(5, 65000));
        AllTen(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4));
        AllTen(make_int1(-42), make_int1(99));
        AllTen(make_int2(-42, 99), make_int2(11, -22));
        AllTen(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40));
        AllTen(make_uint1(3000000000u), make_uint1(7u));
        AllTen(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue));
        AllTen(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u));
        AllTen(make_longlong1(-9876543210L), make_longlong1(1234567890L));
        AllTen(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L));
        AllTen(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L));
        AllTen(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL));
        AllTen(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL));
        AllTen(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL));
        AllTen(make_float1(-1.5f), make_float1(float.Epsilon));
        AllTen(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f));
        AllTen(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f));
        AllTen(make_double1(-2.5), make_double1(double.Epsilon));
        AllTen(make_double2(-2.5, 3.125), make_double2(4.5, -5.75));
        AllTen(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0));
    }

    [Fact]
    public void ATypeThatCudaDoesNotAcceptIsRefusedByName()
    {
        Refused<char>();
        Refused<decimal>();
        Refused<OwnStruct>();
    }

    [Fact]
    public void LdgAndStwbRoundTripFundamentals()
    {
        RoundTrip(true, false, __stwb, __ldg);
        RoundTrip((sbyte)-11, (sbyte)22, __stwb, __ldg);
        RoundTrip((byte)200, (byte)17, __stwb, __ldg);
        RoundTrip((short)-300, (short)456, __stwb, __ldg);
        RoundTrip((ushort)40000, (ushort)123, __stwb, __ldg);
        RoundTrip(-42, 99, __stwb, __ldg);
        RoundTrip(3000000000u, 7u, __stwb, __ldg);
        RoundTrip(new CLong(-123456), new CLong(654321), __stwb, __ldg);
        RoundTrip(new CULong(3000000000u), new CULong(42u), __stwb, __ldg);
        RoundTrip(-9876543210L, 1234567890L, __stwb, __ldg);
        RoundTrip(ulong.MaxValue, 123UL, __stwb, __ldg);
        RoundTrip(-1.5f, float.Epsilon, __stwb, __ldg);
        RoundTrip(-2.5, double.Epsilon, __stwb, __ldg);
    }

    [Fact]
    public void LdgAndStwbRoundTripVectors()
    {
        RoundTrip(make_char1(-11), make_char1(22), __stwb, __ldg);
        RoundTrip(make_char2(-11, 22), make_char2(33, -44), __stwb, __ldg);
        RoundTrip(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8), __stwb, __ldg);
        RoundTrip(make_uchar1(200), make_uchar1(17), __stwb, __ldg);
        RoundTrip(make_uchar2(10, 200), make_uchar2(250, 3), __stwb, __ldg);
        RoundTrip(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6), __stwb, __ldg);
        RoundTrip(make_short1(-300), make_short1(456), __stwb, __ldg);
        RoundTrip(make_short2(-300, 456), make_short2(789, -101), __stwb, __ldg);
        RoundTrip(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7), __stwb, __ldg);
        RoundTrip(make_ushort1(40000), make_ushort1(123), __stwb, __ldg);
        RoundTrip(make_ushort2(40000, 123), make_ushort2(5, 65000), __stwb, __ldg);
        RoundTrip(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4), __stwb, __ldg);
        RoundTrip(make_int1(-42), make_int1(99), __stwb, __ldg);
        RoundTrip(make_int2(-42, 99), make_int2(11, -22), __stwb, __ldg);
        RoundTrip(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40), __stwb, __ldg);
        RoundTrip(make_uint1(3000000000u), make_uint1(7u), __stwb, __ldg);
        RoundTrip(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue), __stwb, __ldg);
        RoundTrip(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u), __stwb, __ldg);
        RoundTrip(make_longlong1(-9876543210L), make_longlong1(1234567890L), __stwb, __ldg);
        RoundTrip(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L), __stwb, __ldg);
        RoundTrip(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L), __stwb, __ldg);
        RoundTrip(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL), __stwb, __ldg);
        RoundTrip(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL), __stwb, __ldg);
        RoundTrip(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL), __stwb, __ldg);
        RoundTrip(make_float1(-1.5f), make_float1(float.Epsilon), __stwb, __ldg);
        RoundTrip(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f), __stwb, __ldg);
        RoundTrip(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f), __stwb, __ldg);
        RoundTrip(make_double1(-2.5), make_double1(double.Epsilon), __stwb, __ldg);
        RoundTrip(make_double2(-2.5, 3.125), make_double2(4.5, -5.75), __stwb, __ldg);
        RoundTrip(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0), __stwb, __ldg);
    }

    [Fact]
    public void LdcgAndStcgRoundTripFundamentals()
    {
        RoundTrip(true, false, __stcg, __ldcg);
        RoundTrip((sbyte)-11, (sbyte)22, __stcg, __ldcg);
        RoundTrip((byte)200, (byte)17, __stcg, __ldcg);
        RoundTrip((short)-300, (short)456, __stcg, __ldcg);
        RoundTrip((ushort)40000, (ushort)123, __stcg, __ldcg);
        RoundTrip(-42, 99, __stcg, __ldcg);
        RoundTrip(3000000000u, 7u, __stcg, __ldcg);
        RoundTrip(new CLong(-123456), new CLong(654321), __stcg, __ldcg);
        RoundTrip(new CULong(3000000000u), new CULong(42u), __stcg, __ldcg);
        RoundTrip(-9876543210L, 1234567890L, __stcg, __ldcg);
        RoundTrip(ulong.MaxValue, 123UL, __stcg, __ldcg);
        RoundTrip(-1.5f, float.Epsilon, __stcg, __ldcg);
        RoundTrip(-2.5, double.Epsilon, __stcg, __ldcg);
    }

    [Fact]
    public void LdcgAndStcgRoundTripVectors()
    {
        RoundTrip(make_char1(-11), make_char1(22), __stcg, __ldcg);
        RoundTrip(make_char2(-11, 22), make_char2(33, -44), __stcg, __ldcg);
        RoundTrip(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8), __stcg, __ldcg);
        RoundTrip(make_uchar1(200), make_uchar1(17), __stcg, __ldcg);
        RoundTrip(make_uchar2(10, 200), make_uchar2(250, 3), __stcg, __ldcg);
        RoundTrip(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6), __stcg, __ldcg);
        RoundTrip(make_short1(-300), make_short1(456), __stcg, __ldcg);
        RoundTrip(make_short2(-300, 456), make_short2(789, -101), __stcg, __ldcg);
        RoundTrip(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7), __stcg, __ldcg);
        RoundTrip(make_ushort1(40000), make_ushort1(123), __stcg, __ldcg);
        RoundTrip(make_ushort2(40000, 123), make_ushort2(5, 65000), __stcg, __ldcg);
        RoundTrip(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4), __stcg, __ldcg);
        RoundTrip(make_int1(-42), make_int1(99), __stcg, __ldcg);
        RoundTrip(make_int2(-42, 99), make_int2(11, -22), __stcg, __ldcg);
        RoundTrip(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40), __stcg, __ldcg);
        RoundTrip(make_uint1(3000000000u), make_uint1(7u), __stcg, __ldcg);
        RoundTrip(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue), __stcg, __ldcg);
        RoundTrip(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u), __stcg, __ldcg);
        RoundTrip(make_longlong1(-9876543210L), make_longlong1(1234567890L), __stcg, __ldcg);
        RoundTrip(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L), __stcg, __ldcg);
        RoundTrip(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L), __stcg, __ldcg);
        RoundTrip(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL), __stcg, __ldcg);
        RoundTrip(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL), __stcg, __ldcg);
        RoundTrip(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL), __stcg, __ldcg);
        RoundTrip(make_float1(-1.5f), make_float1(float.Epsilon), __stcg, __ldcg);
        RoundTrip(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f), __stcg, __ldcg);
        RoundTrip(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f), __stcg, __ldcg);
        RoundTrip(make_double1(-2.5), make_double1(double.Epsilon), __stcg, __ldcg);
        RoundTrip(make_double2(-2.5, 3.125), make_double2(4.5, -5.75), __stcg, __ldcg);
        RoundTrip(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0), __stcg, __ldcg);
    }

    [Fact]
    public void LdcaAndStcsRoundTripFundamentals()
    {
        RoundTrip(true, false, __stcs, __ldca);
        RoundTrip((sbyte)-11, (sbyte)22, __stcs, __ldca);
        RoundTrip((byte)200, (byte)17, __stcs, __ldca);
        RoundTrip((short)-300, (short)456, __stcs, __ldca);
        RoundTrip((ushort)40000, (ushort)123, __stcs, __ldca);
        RoundTrip(-42, 99, __stcs, __ldca);
        RoundTrip(3000000000u, 7u, __stcs, __ldca);
        RoundTrip(new CLong(-123456), new CLong(654321), __stcs, __ldca);
        RoundTrip(new CULong(3000000000u), new CULong(42u), __stcs, __ldca);
        RoundTrip(-9876543210L, 1234567890L, __stcs, __ldca);
        RoundTrip(ulong.MaxValue, 123UL, __stcs, __ldca);
        RoundTrip(-1.5f, float.Epsilon, __stcs, __ldca);
        RoundTrip(-2.5, double.Epsilon, __stcs, __ldca);
    }

    [Fact]
    public void LdcaAndStcsRoundTripVectors()
    {
        RoundTrip(make_char1(-11), make_char1(22), __stcs, __ldca);
        RoundTrip(make_char2(-11, 22), make_char2(33, -44), __stcs, __ldca);
        RoundTrip(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8), __stcs, __ldca);
        RoundTrip(make_uchar1(200), make_uchar1(17), __stcs, __ldca);
        RoundTrip(make_uchar2(10, 200), make_uchar2(250, 3), __stcs, __ldca);
        RoundTrip(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6), __stcs, __ldca);
        RoundTrip(make_short1(-300), make_short1(456), __stcs, __ldca);
        RoundTrip(make_short2(-300, 456), make_short2(789, -101), __stcs, __ldca);
        RoundTrip(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7), __stcs, __ldca);
        RoundTrip(make_ushort1(40000), make_ushort1(123), __stcs, __ldca);
        RoundTrip(make_ushort2(40000, 123), make_ushort2(5, 65000), __stcs, __ldca);
        RoundTrip(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4), __stcs, __ldca);
        RoundTrip(make_int1(-42), make_int1(99), __stcs, __ldca);
        RoundTrip(make_int2(-42, 99), make_int2(11, -22), __stcs, __ldca);
        RoundTrip(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40), __stcs, __ldca);
        RoundTrip(make_uint1(3000000000u), make_uint1(7u), __stcs, __ldca);
        RoundTrip(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue), __stcs, __ldca);
        RoundTrip(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u), __stcs, __ldca);
        RoundTrip(make_longlong1(-9876543210L), make_longlong1(1234567890L), __stcs, __ldca);
        RoundTrip(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L), __stcs, __ldca);
        RoundTrip(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L), __stcs, __ldca);
        RoundTrip(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL), __stcs, __ldca);
        RoundTrip(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL), __stcs, __ldca);
        RoundTrip(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL), __stcs, __ldca);
        RoundTrip(make_float1(-1.5f), make_float1(float.Epsilon), __stcs, __ldca);
        RoundTrip(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f), __stcs, __ldca);
        RoundTrip(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f), __stcs, __ldca);
        RoundTrip(make_double1(-2.5), make_double1(double.Epsilon), __stcs, __ldca);
        RoundTrip(make_double2(-2.5, 3.125), make_double2(4.5, -5.75), __stcs, __ldca);
        RoundTrip(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0), __stcs, __ldca);
    }

    [Fact]
    public void LdcsAndStwtRoundTripFundamentals()
    {
        RoundTrip(true, false, __stwt, __ldcs);
        RoundTrip((sbyte)-11, (sbyte)22, __stwt, __ldcs);
        RoundTrip((byte)200, (byte)17, __stwt, __ldcs);
        RoundTrip((short)-300, (short)456, __stwt, __ldcs);
        RoundTrip((ushort)40000, (ushort)123, __stwt, __ldcs);
        RoundTrip(-42, 99, __stwt, __ldcs);
        RoundTrip(3000000000u, 7u, __stwt, __ldcs);
        RoundTrip(new CLong(-123456), new CLong(654321), __stwt, __ldcs);
        RoundTrip(new CULong(3000000000u), new CULong(42u), __stwt, __ldcs);
        RoundTrip(-9876543210L, 1234567890L, __stwt, __ldcs);
        RoundTrip(ulong.MaxValue, 123UL, __stwt, __ldcs);
        RoundTrip(-1.5f, float.Epsilon, __stwt, __ldcs);
        RoundTrip(-2.5, double.Epsilon, __stwt, __ldcs);
    }

    [Fact]
    public void LdcsAndStwtRoundTripVectors()
    {
        RoundTrip(make_char1(-11), make_char1(22), __stwt, __ldcs);
        RoundTrip(make_char2(-11, 22), make_char2(33, -44), __stwt, __ldcs);
        RoundTrip(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8), __stwt, __ldcs);
        RoundTrip(make_uchar1(200), make_uchar1(17), __stwt, __ldcs);
        RoundTrip(make_uchar2(10, 200), make_uchar2(250, 3), __stwt, __ldcs);
        RoundTrip(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6), __stwt, __ldcs);
        RoundTrip(make_short1(-300), make_short1(456), __stwt, __ldcs);
        RoundTrip(make_short2(-300, 456), make_short2(789, -101), __stwt, __ldcs);
        RoundTrip(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7), __stwt, __ldcs);
        RoundTrip(make_ushort1(40000), make_ushort1(123), __stwt, __ldcs);
        RoundTrip(make_ushort2(40000, 123), make_ushort2(5, 65000), __stwt, __ldcs);
        RoundTrip(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4), __stwt, __ldcs);
        RoundTrip(make_int1(-42), make_int1(99), __stwt, __ldcs);
        RoundTrip(make_int2(-42, 99), make_int2(11, -22), __stwt, __ldcs);
        RoundTrip(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40), __stwt, __ldcs);
        RoundTrip(make_uint1(3000000000u), make_uint1(7u), __stwt, __ldcs);
        RoundTrip(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue), __stwt, __ldcs);
        RoundTrip(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u), __stwt, __ldcs);
        RoundTrip(make_longlong1(-9876543210L), make_longlong1(1234567890L), __stwt, __ldcs);
        RoundTrip(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L), __stwt, __ldcs);
        RoundTrip(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L), __stwt, __ldcs);
        RoundTrip(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL), __stwt, __ldcs);
        RoundTrip(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL), __stwt, __ldcs);
        RoundTrip(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL), __stwt, __ldcs);
        RoundTrip(make_float1(-1.5f), make_float1(float.Epsilon), __stwt, __ldcs);
        RoundTrip(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f), __stwt, __ldcs);
        RoundTrip(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f), __stwt, __ldcs);
        RoundTrip(make_double1(-2.5), make_double1(double.Epsilon), __stwt, __ldcs);
        RoundTrip(make_double2(-2.5, 3.125), make_double2(4.5, -5.75), __stwt, __ldcs);
        RoundTrip(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0), __stwt, __ldcs);
    }

    [Fact]
    public void LdluAndStwbRoundTripFundamentals()
    {
        RoundTrip(true, false, __stwb, __ldlu);
        RoundTrip((sbyte)-11, (sbyte)22, __stwb, __ldlu);
        RoundTrip((byte)200, (byte)17, __stwb, __ldlu);
        RoundTrip((short)-300, (short)456, __stwb, __ldlu);
        RoundTrip((ushort)40000, (ushort)123, __stwb, __ldlu);
        RoundTrip(-42, 99, __stwb, __ldlu);
        RoundTrip(3000000000u, 7u, __stwb, __ldlu);
        RoundTrip(new CLong(-123456), new CLong(654321), __stwb, __ldlu);
        RoundTrip(new CULong(3000000000u), new CULong(42u), __stwb, __ldlu);
        RoundTrip(-9876543210L, 1234567890L, __stwb, __ldlu);
        RoundTrip(ulong.MaxValue, 123UL, __stwb, __ldlu);
        RoundTrip(-1.5f, float.Epsilon, __stwb, __ldlu);
        RoundTrip(-2.5, double.Epsilon, __stwb, __ldlu);
    }

    [Fact]
    public void LdluAndStwbRoundTripVectors()
    {
        RoundTrip(make_char1(-11), make_char1(22), __stwb, __ldlu);
        RoundTrip(make_char2(-11, 22), make_char2(33, -44), __stwb, __ldlu);
        RoundTrip(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8), __stwb, __ldlu);
        RoundTrip(make_uchar1(200), make_uchar1(17), __stwb, __ldlu);
        RoundTrip(make_uchar2(10, 200), make_uchar2(250, 3), __stwb, __ldlu);
        RoundTrip(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6), __stwb, __ldlu);
        RoundTrip(make_short1(-300), make_short1(456), __stwb, __ldlu);
        RoundTrip(make_short2(-300, 456), make_short2(789, -101), __stwb, __ldlu);
        RoundTrip(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7), __stwb, __ldlu);
        RoundTrip(make_ushort1(40000), make_ushort1(123), __stwb, __ldlu);
        RoundTrip(make_ushort2(40000, 123), make_ushort2(5, 65000), __stwb, __ldlu);
        RoundTrip(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4), __stwb, __ldlu);
        RoundTrip(make_int1(-42), make_int1(99), __stwb, __ldlu);
        RoundTrip(make_int2(-42, 99), make_int2(11, -22), __stwb, __ldlu);
        RoundTrip(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40), __stwb, __ldlu);
        RoundTrip(make_uint1(3000000000u), make_uint1(7u), __stwb, __ldlu);
        RoundTrip(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue), __stwb, __ldlu);
        RoundTrip(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u), __stwb, __ldlu);
        RoundTrip(make_longlong1(-9876543210L), make_longlong1(1234567890L), __stwb, __ldlu);
        RoundTrip(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L), __stwb, __ldlu);
        RoundTrip(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L), __stwb, __ldlu);
        RoundTrip(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL), __stwb, __ldlu);
        RoundTrip(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL), __stwb, __ldlu);
        RoundTrip(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL), __stwb, __ldlu);
        RoundTrip(make_float1(-1.5f), make_float1(float.Epsilon), __stwb, __ldlu);
        RoundTrip(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f), __stwb, __ldlu);
        RoundTrip(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f), __stwb, __ldlu);
        RoundTrip(make_double1(-2.5), make_double1(double.Epsilon), __stwb, __ldlu);
        RoundTrip(make_double2(-2.5, 3.125), make_double2(4.5, -5.75), __stwb, __ldlu);
        RoundTrip(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0), __stwb, __ldlu);
    }

    [Fact]
    public void LdcvAndStwtRoundTripFundamentals()
    {
        RoundTrip(true, false, __stwt, __ldcv);
        RoundTrip((sbyte)-11, (sbyte)22, __stwt, __ldcv);
        RoundTrip((byte)200, (byte)17, __stwt, __ldcv);
        RoundTrip((short)-300, (short)456, __stwt, __ldcv);
        RoundTrip((ushort)40000, (ushort)123, __stwt, __ldcv);
        RoundTrip(-42, 99, __stwt, __ldcv);
        RoundTrip(3000000000u, 7u, __stwt, __ldcv);
        RoundTrip(new CLong(-123456), new CLong(654321), __stwt, __ldcv);
        RoundTrip(new CULong(3000000000u), new CULong(42u), __stwt, __ldcv);
        RoundTrip(-9876543210L, 1234567890L, __stwt, __ldcv);
        RoundTrip(ulong.MaxValue, 123UL, __stwt, __ldcv);
        RoundTrip(-1.5f, float.Epsilon, __stwt, __ldcv);
        RoundTrip(-2.5, double.Epsilon, __stwt, __ldcv);
    }

    [Fact]
    public void LdcvAndStwtRoundTripVectors()
    {
        RoundTrip(make_char1(-11), make_char1(22), __stwt, __ldcv);
        RoundTrip(make_char2(-11, 22), make_char2(33, -44), __stwt, __ldcv);
        RoundTrip(make_char4(-120, -1, 2, 120), make_char4(5, -6, 7, -8), __stwt, __ldcv);
        RoundTrip(make_uchar1(200), make_uchar1(17), __stwt, __ldcv);
        RoundTrip(make_uchar2(10, 200), make_uchar2(250, 3), __stwt, __ldcv);
        RoundTrip(make_uchar4(1, 127, 200, 255), make_uchar4(9, 8, 7, 6), __stwt, __ldcv);
        RoundTrip(make_short1(-300), make_short1(456), __stwt, __ldcv);
        RoundTrip(make_short2(-300, 456), make_short2(789, -101), __stwt, __ldcv);
        RoundTrip(make_short4(-30000, -1, 123, 30000), make_short4(4, -5, 6, -7), __stwt, __ldcv);
        RoundTrip(make_ushort1(40000), make_ushort1(123), __stwt, __ldcv);
        RoundTrip(make_ushort2(40000, 123), make_ushort2(5, 65000), __stwt, __ldcv);
        RoundTrip(make_ushort4(10, 200, 40000, 65000), make_ushort4(1, 2, 3, 4), __stwt, __ldcv);
        RoundTrip(make_int1(-42), make_int1(99), __stwt, __ldcv);
        RoundTrip(make_int2(-42, 99), make_int2(11, -22), __stwt, __ldcv);
        RoundTrip(make_int4(-1, 2, -3, 4), make_int4(10, -20, 30, -40), __stwt, __ldcv);
        RoundTrip(make_uint1(3000000000u), make_uint1(7u), __stwt, __ldcv);
        RoundTrip(make_uint2(3000000000u, 7u), make_uint2(8u, uint.MaxValue), __stwt, __ldcv);
        RoundTrip(make_uint4(1u, 2u, 3000000000u, uint.MaxValue), make_uint4(9u, 8u, 7u, 6u), __stwt, __ldcv);
        RoundTrip(make_longlong1(-9876543210L), make_longlong1(1234567890L), __stwt, __ldcv);
        RoundTrip(make_longlong2(-9876543210L, 1234567890L), make_longlong2(long.MinValue, 5L), __stwt, __ldcv);
        RoundTrip(make_longlong4(long.MinValue, -1L, 2L, long.MaxValue), make_longlong4(3L, -4L, 5L, -6L), __stwt, __ldcv);
        RoundTrip(make_ulonglong1(ulong.MaxValue), make_ulonglong1(123UL), __stwt, __ldcv);
        RoundTrip(make_ulonglong2(ulong.MaxValue, 123UL), make_ulonglong2(456UL, 789UL), __stwt, __ldcv);
        RoundTrip(make_ulonglong4(1UL, 2UL, 0x0123_4567_89AB_CDEFUL, ulong.MaxValue), make_ulonglong4(9UL, 8UL, 7UL, 6UL), __stwt, __ldcv);
        RoundTrip(make_float1(-1.5f), make_float1(float.Epsilon), __stwt, __ldcv);
        RoundTrip(make_float2(-1.5f, 2.25f), make_float2(3.5f, -4.75f), __stwt, __ldcv);
        RoundTrip(make_float4(-1.5f, 2.25f, float.Epsilon, -4.75f), make_float4(5.0f, -6.0f, 7.0f, -8.0f), __stwt, __ldcv);
        RoundTrip(make_double1(-2.5), make_double1(double.Epsilon), __stwt, __ldcv);
        RoundTrip(make_double2(-2.5, 3.125), make_double2(4.5, -5.75), __stwt, __ldcv);
        RoundTrip(make_double4(-2.5, 3.125, double.Epsilon, -5.75), make_double4(6.0, -7.0, 8.0, -9.0), __stwt, __ldcv);
    }

    [Fact]
    public void FloatingPointSignAndSubnormalBitsArePreserved()
    {
        RoundTripFloatBits(__stwb, __ldg);
        RoundTripFloatBits(__stcg, __ldcg);
        RoundTripFloatBits(__stcs, __ldca);
        RoundTripFloatBits(__stwt, __ldcs);
        RoundTripFloatBits(__stwb, __ldlu);
        RoundTripFloatBits(__stwt, __ldcv);
        RoundTripDoubleBits(__stwb, __ldg);
        RoundTripDoubleBits(__stcg, __ldcg);
        RoundTripDoubleBits(__stcs, __ldca);
        RoundTripDoubleBits(__stwt, __ldcs);
        RoundTripDoubleBits(__stwb, __ldlu);
        RoundTripDoubleBits(__stwt, __ldcv);
        RoundTripFloat4Bits(__stwb, __ldg);
        RoundTripFloat4Bits(__stcg, __ldcg);
        RoundTripFloat4Bits(__stcs, __ldca);
        RoundTripFloat4Bits(__stwt, __ldcv);
        RoundTripDouble4Bits(__stwb, __ldg);
        RoundTripDouble4Bits(__stcg, __ldcg);
        RoundTripDouble4Bits(__stcs, __ldca);
        RoundTripDouble4Bits(__stwt, __ldcv);
    }

    [Fact]
    public void StwtAndLdcvPublishDataAndPayloadsAcrossThreads()
    {
        var expectedLong = new CLong(-123456);
        var expectedVec = make_int4(11, -22, 33, -44);
        var matched = 0;

        launch(4, 64, () =>
        {
            ref var flag = ref shared<int>("flag");
            ref var longData = ref shared<CLong>("longData");
            ref var vecData = ref shared<int4>("vecData");
            if (threadIdx.x == 63)
            {
                __stwt(ref longData, expectedLong);
                __stwt(ref vecData, expectedVec);
                __stwt(ref flag, 1);
            }
            else
            {
                while (__ldcv(ref flag) == 0)
                {
                    __nanosleep(1000);
                }

                var actualVec = __ldcv(ref vecData);
                if (__ldcv(ref longData).Equals(expectedLong)
                    && actualVec.x == expectedVec.x
                    && actualVec.y == expectedVec.y
                    && actualVec.z == expectedVec.z
                    && actualVec.w == expectedVec.w)
                {
                    Interlocked.Increment(ref matched);
                }
            }
        });

        Assert.Equal(4 * 63, matched);
    }

    [Fact]
    public void StwtAndLdcvPublishVectorBehindCLongFlagAcrossThreads()
    {
        var expected = make_double4(-0.0, double.Epsilon, -3.5, 4.25);
        var matched = 0;

        launch(2, 32, () =>
        {
            ref var flag = ref shared<CLong>("flag");
            ref var payload = ref shared<double4>("payload");
            if (threadIdx.x == 31)
            {
                __stwt(ref payload, expected);
                __stwt(ref flag, new CLong(1));
            }
            else
            {
                while (__ldcv(ref flag).Value == 0)
                {
                    __nanosleep(1000);
                }

                var actual = __ldcv(ref payload);
                if (SameDoubleBits(expected.x, actual.x)
                    && SameDoubleBits(expected.y, actual.y)
                    && SameDoubleBits(expected.z, actual.z)
                    && SameDoubleBits(expected.w, actual.w))
                {
                    Interlocked.Increment(ref matched);
                }
            }
        });

        Assert.Equal(2 * 31, matched);
    }

    [Fact]
    public void AnExceptionStopsThreadsSpinningOnLdcvAndLdg()
    {
        var intFlag = 0;
        var longFlag = default(CLong);

        Assert.Throws<ArithmeticException>(() => launch(1, 4, () =>
        {
            if (threadIdx.x == 0)
            {
                while (__ldcv(ref intFlag) == 0)
                {
                    Thread.Yield();
                }
            }
            else if (threadIdx.x == 1)
            {
                while (__ldg(ref intFlag) == 0)
                {
                    Thread.Yield();
                }
            }
            else if (threadIdx.x == 2)
            {
                while (__ldcv(ref longFlag).Value == 0)
                {
                    Thread.Yield();
                }
            }
            else
            {
                throw new ArithmeticException("stop");
            }
        }));
    }

    private static void AllTen<T>(T first, T second)
        where T : unmanaged
    {
        Store<T>[] stores = [__stwb, __stcg, __stcs, __stwt];
        Load<T>[] loads = [__ldg, __ldca, __ldcg, __ldcs, __ldlu, __ldcv];

        foreach (var store in stores)
        {
            foreach (var load in loads)
            {
                RoundTrip(first, second, store, load);
            }
        }
    }

    private static void Refused<T>()
        where T : unmanaged
    {
        RefusedLoad<T>(nameof(__ldg), __ldg);
        RefusedLoad<T>(nameof(__ldca), __ldca);
        RefusedLoad<T>(nameof(__ldcg), __ldcg);
        RefusedLoad<T>(nameof(__ldcs), __ldcs);
        RefusedLoad<T>(nameof(__ldlu), __ldlu);
        RefusedLoad<T>(nameof(__ldcv), __ldcv);
        RefusedStore<T>(nameof(__stwb), __stwb);
        RefusedStore<T>(nameof(__stcg), __stcg);
        RefusedStore<T>(nameof(__stcs), __stcs);
        RefusedStore<T>(nameof(__stwt), __stwt);
    }

    private static void RefusedLoad<T>(string call, Load<T> load)
        where T : unmanaged
    {
        var location = default(T);

        var error = Assert.Throws<NotSupportedException>(() => _ = load(ref location));

        Assert.Equal($"{call} doesn't accept {typeof(T)}.", error.Message);
    }

    private static void RefusedStore<T>(string call, Store<T> store)
        where T : unmanaged
    {
        var location = default(T);

        var error = Assert.Throws<NotSupportedException>(() => store(ref location, default));

        Assert.Equal($"{call} doesn't accept {typeof(T)}.", error.Message);
    }

    private static void RoundTrip<T>(T first, T second, Store<T> store, Load<T> load)
        where T : struct
    {
        var location = default(T);

        store(ref location, first);
        Assert.Equal(first, location);
        Assert.Equal(first, load(ref location));

        store(ref location, second);
        Assert.Equal(second, location);
        Assert.Equal(second, load(ref location));
    }

    private static void RoundTripFloatBits(Store<float> store, Load<float> load)
    {
        float[] values = [-0.0f, 0.0f, float.Epsilon, -float.Epsilon];
        var location = 0.0f;

        foreach (var value in values)
        {
            store(ref location, value);
            Assert.Equal(BitConverter.SingleToInt32Bits(value), BitConverter.SingleToInt32Bits(location));
            Assert.Equal(BitConverter.SingleToInt32Bits(value), BitConverter.SingleToInt32Bits(load(ref location)));
        }
    }

    private static void RoundTripDoubleBits(Store<double> store, Load<double> load)
    {
        double[] values = [-0.0, 0.0, double.Epsilon, -double.Epsilon];
        var location = 0.0;

        foreach (var value in values)
        {
            store(ref location, value);
            Assert.Equal(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(location));
            Assert.Equal(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(load(ref location)));
        }
    }

    private static void RoundTripFloat4Bits(Store<float4> store, Load<float4> load)
    {
        var expected = make_float4(-0.0f, 0.0f, float.Epsilon, -float.Epsilon);
        var location = default(float4);

        store(ref location, expected);
        var actual = load(ref location);

        Assert.Equal(BitConverter.SingleToInt32Bits(expected.x), BitConverter.SingleToInt32Bits(actual.x));
        Assert.Equal(BitConverter.SingleToInt32Bits(expected.y), BitConverter.SingleToInt32Bits(actual.y));
        Assert.Equal(BitConverter.SingleToInt32Bits(expected.z), BitConverter.SingleToInt32Bits(actual.z));
        Assert.Equal(BitConverter.SingleToInt32Bits(expected.w), BitConverter.SingleToInt32Bits(actual.w));
    }

    private static void RoundTripDouble4Bits(Store<double4> store, Load<double4> load)
    {
        var expected = make_double4(-0.0, 0.0, double.Epsilon, -double.Epsilon);
        var location = default(double4);

        store(ref location, expected);
        var actual = load(ref location);

        Assert.Equal(BitConverter.DoubleToInt64Bits(expected.x), BitConverter.DoubleToInt64Bits(actual.x));
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected.y), BitConverter.DoubleToInt64Bits(actual.y));
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected.z), BitConverter.DoubleToInt64Bits(actual.z));
        Assert.Equal(BitConverter.DoubleToInt64Bits(expected.w), BitConverter.DoubleToInt64Bits(actual.w));
    }

    private static bool SameDoubleBits(double expected, double actual) =>
        BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual);
}
