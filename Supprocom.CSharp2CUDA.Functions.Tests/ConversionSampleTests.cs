using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// Int, uint and float inputs: every 4099th bit pattern and those around the powers of two, the ends of the integer
/// ranges and the first ties. A double holds each input exactly, so the expected result comes from the double: its
/// nearest float moved one step where the direction asks for it, or its whole number, clamped.
/// </summary>
public sealed class ConversionSampleTests
{
    private const ulong Stride = 4099;

    [Fact]
    public void IntAndUintToFloat() => Sample(IntegerEdges(), bits =>
    {
        var i = (int)bits;
        return Floats(i, CudaCalls.__int2float_rn(i), CudaCalls.__int2float_rz(i), CudaCalls.__int2float_ru(i), CudaCalls.__int2float_rd(i))
            && Floats(bits, CudaCalls.__uint2float_rn(bits), CudaCalls.__uint2float_rz(bits), CudaCalls.__uint2float_ru(bits), CudaCalls.__uint2float_rd(bits));
    });

    [Fact]
    public void FloatToInt() => Sample(FloatEdges(), bits =>
    {
        var x = BitConverter.UInt32BitsToSingle(bits);
        double d = x;
        var nan = float.IsNaN(x);
        return CudaFloat.__float2int_rn(x) == Int(nan, Math.Round(d, MidpointRounding.ToEven))
            && CudaFloat.__float2int_rz(x) == Int(nan, Math.Truncate(d))
            && CudaFloat.__float2int_ru(x) == Int(nan, Math.Ceiling(d))
            && CudaFloat.__float2int_rd(x) == Int(nan, Math.Floor(d))
            && CudaFloat.__float2uint_rn(x) == Uint(nan, Math.Round(d, MidpointRounding.ToEven))
            && CudaFloat.__float2uint_rz(x) == Uint(nan, Math.Truncate(d))
            && CudaFloat.__float2uint_ru(x) == Uint(nan, Math.Ceiling(d))
            && CudaFloat.__float2uint_rd(x) == Uint(nan, Math.Floor(d));
    });

    [Fact]
    public void FloatToLong() => Sample(FloatEdges(), bits =>
    {
        var x = BitConverter.UInt32BitsToSingle(bits);
        double d = x;
        var nan = float.IsNaN(x);
        return CudaFloat.__float2ll_rn(x) == Long(nan, Math.Round(d, MidpointRounding.ToEven))
            && CudaFloat.__float2ll_rz(x) == Long(nan, Math.Truncate(d))
            && CudaFloat.__float2ll_ru(x) == Long(nan, Math.Ceiling(d))
            && CudaFloat.__float2ll_rd(x) == Long(nan, Math.Floor(d))
            && CudaFloat.__float2ull_rn(x) == Ulong(nan, Math.Round(d, MidpointRounding.ToEven))
            && CudaFloat.__float2ull_rz(x) == Ulong(nan, Math.Truncate(d))
            && CudaFloat.__float2ull_ru(x) == Ulong(nan, Math.Ceiling(d))
            && CudaFloat.__float2ull_rd(x) == Ulong(nan, Math.Floor(d));
    });

    private static void Sample(IEnumerable<uint> edges, Func<uint, bool> holds)
    {
        for (var bits = 0UL; bits <= uint.MaxValue; bits += Stride)
        {
            if (!holds((uint)bits))
            {
                Assert.Fail($"wrong result at bits 0x{bits:x8}");
            }
        }

        foreach (var bits in edges)
        {
            Assert.True(holds(bits), $"wrong result at bits 0x{bits:x8}");
        }
    }

    // the integers around every power of two, with both signs; 2^31 and 2^32 are the ends of int and uint
    private static IEnumerable<uint> IntegerEdges()
    {
        for (var power = 0; power <= 32; power++)
        {
            for (var step = -3L; step <= 3; step++)
            {
                var value = (1L << power) + step;
                yield return (uint)value;
                yield return (uint)-value;
            }
        }
    }

    // the floats around every power of two (2^31, 2^32, 2^63 and 2^64 end the integer ranges) and around the first ties
    private static IEnumerable<uint> FloatEdges()
    {
        var centres = Enumerable.Range(-149, 277).Select(power => MathF.ScaleB(1, power)).Concat([0, 1.5f, 2.5f, 3.5f, float.PositiveInfinity]);
        foreach (var centre in centres)
        {
            foreach (var value in new[] { MathF.BitDecrement(centre), centre, MathF.BitIncrement(centre) })
            {
                yield return BitConverter.SingleToUInt32Bits(value);
                yield return BitConverter.SingleToUInt32Bits(-value);
            }
        }
    }

    private static bool Floats(double x, float nearest, float towardZero, float up, float down)
    {
        var f = (float)x;
        var below = f > x ? MathF.BitDecrement(f) : f;
        var above = f < x ? MathF.BitIncrement(f) : f;
        return Bits(nearest) == Bits(f)
            && Bits(up) == Bits(above)
            && Bits(down) == Bits(below)
            && Bits(towardZero) == Bits(x < 0 ? above : below);
    }

    private static int Bits(float x) => BitConverter.SingleToInt32Bits(x);

    private static int Int(bool nan, double whole) =>
        nan ? 0 : (int)Math.Clamp(whole, int.MinValue, int.MaxValue);

    private static uint Uint(bool nan, double whole) =>
        nan ? 0 : (uint)Math.Clamp(whole, 0, uint.MaxValue);

    // 2^63 and 2^64 are the first doubles past the ends of long and ulong.
    private static long Long(bool nan, double whole) =>
        nan || whole < long.MinValue ? long.MinValue
        : whole >= 9223372036854775808.0 ? long.MaxValue
        : (long)whole;

    private static ulong Ulong(bool nan, double whole) =>
        nan ? 1UL << 63
        : whole >= 18446744073709551616.0 ? ulong.MaxValue
        : whole <= 0 ? 0
        : (ulong)whole;
}
