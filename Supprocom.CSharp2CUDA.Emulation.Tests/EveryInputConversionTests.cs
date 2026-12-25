using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>
/// Every int, uint and float input. A double holds each of them exactly, so the expected result comes from the
/// double: its nearest float moved one step where the direction asks for it, or its whole number, clamped.
/// </summary>
[Trait("Category", "EveryInput")]
public sealed class EveryInputConversionTests
{
    [Fact]
    public void EveryIntAndUintToFloat() => Every(bits =>
    {
        var i = (int)bits;
        return Floats(i, Cuda.__int2float_rn(i), Cuda.__int2float_rz(i), Cuda.__int2float_ru(i), Cuda.__int2float_rd(i))
            && Floats(bits, Cuda.__uint2float_rn(bits), Cuda.__uint2float_rz(bits), Cuda.__uint2float_ru(bits), Cuda.__uint2float_rd(bits));
    });

    [Fact]
    public void EveryFloatToInt() => Every(bits =>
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
    public void EveryFloatToLong() => Every(bits =>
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

    private static void Every(Func<uint, bool> holds)
    {
        var wrong = -1L;
        Parallel.For(0, 1 << 16, new ParallelOptions { MaxDegreeOfParallelism = 4 }, (high, loop) =>
        {
            for (var low = 0U; low <= 0xFFFF; low++)
            {
                var bits = ((uint)high << 16) | low;
                if (!holds(bits))
                {
                    Interlocked.Exchange(ref wrong, bits);
                    loop.Stop();
                    return;
                }
            }
        });

        Assert.Equal(-1L, wrong);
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
