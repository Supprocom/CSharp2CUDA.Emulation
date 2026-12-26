using System.Reflection;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatMemoryTests
{
    private const uint All = 0xFFFFFFFFu;

    private delegate T Load<T>(ref T address);

    private delegate void Store<T>(ref T address, T value);

    [Fact]
    public void HalfLoadsAndStoresPreserveNanPayloadAndNegZero()
    {
        var sNan = __ushort_as_half(0x7D01);
        var negZero = __ushort_as_half(0x8000);
        foreach (var store in HalfStores())
        {
            foreach (var load in HalfLoads())
            {
                var cell = default(Half);
                store(ref cell, sNan);
                Assert.Equal((ushort)0x7D01, __half_as_ushort(load(ref cell)));
                store(ref cell, negZero);
                Assert.Equal((ushort)0x8000, __half_as_ushort(load(ref cell)));
            }
        }
    }

    [Fact]
    public void Half2LoadsAndStoresPreserveLaneOrderAndBits()
    {
        var pair = new Half2(__ushort_as_half(0x3C00), __ushort_as_half(0x4000));
        var nanNegZero = new Half2(__ushort_as_half(0x7D01), __ushort_as_half(0x8000));
        foreach (var store in Half2Stores())
        {
            foreach (var load in Half2Loads())
            {
                var cell = default(Half2);
                store(ref cell, pair);
                var read = load(ref cell);
                Assert.Equal(((ushort)0x3C00, (ushort)0x4000), (__half_as_ushort(read.x), __half_as_ushort(read.y)));
                store(ref cell, nanNegZero);
                read = load(ref cell);
                Assert.Equal(((ushort)0x7D01, (ushort)0x8000), (__half_as_ushort(read.x), __half_as_ushort(read.y)));
            }
        }
    }

    [Fact]
    public void BFloat16LoadsAndStoresPreserveNanPayloadAndNegZero()
    {
        var sNan = __ushort_as_bfloat16(0x7F81);
        var negZero = __ushort_as_bfloat16(0x8000);
        foreach (var store in Bf16Stores())
        {
            foreach (var load in Bf16Loads())
            {
                var cell = default(BFloat16);
                store(ref cell, sNan);
                Assert.Equal((ushort)0x7F81, __bfloat16_as_ushort(load(ref cell)));
                store(ref cell, negZero);
                Assert.Equal((ushort)0x8000, __bfloat16_as_ushort(load(ref cell)));
            }
        }
    }

    [Fact]
    public void BFloat16x2LoadsAndStoresPreserveLaneOrderAndBits()
    {
        var pair = new BFloat16x2(__ushort_as_bfloat16(0x3F80), __ushort_as_bfloat16(0x4000));
        var nanNegZero = new BFloat16x2(__ushort_as_bfloat16(0x7F81), __ushort_as_bfloat16(0x8000));
        foreach (var store in Bf16x2Stores())
        {
            foreach (var load in Bf16x2Loads())
            {
                var cell = default(BFloat16x2);
                store(ref cell, pair);
                var read = load(ref cell);
                Assert.Equal(((ushort)0x3F80, (ushort)0x4000), (__bfloat16_as_ushort(read.x), __bfloat16_as_ushort(read.y)));
                store(ref cell, nanNegZero);
                read = load(ref cell);
                Assert.Equal(((ushort)0x7F81, (ushort)0x8000), (__bfloat16_as_ushort(read.x), __bfloat16_as_ushort(read.y)));
            }
        }
    }

    [Fact]
    public void HalfShufflesMatchWarpRowsAndPreserveBits()
    {
        var idx = new ushort[32];
        var up = new ushort[32];
        var down = new ushort[32];
        var xor = new ushort[32];
        var nanXor = new ushort[32];
        var subIdx = new ushort[32];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            var v = (Half)lane;
            idx[lane] = __half_as_ushort(__shfl_sync(All, v, 5));
            up[lane] = __half_as_ushort(__shfl_up_sync(All, v, 1));
            down[lane] = __half_as_ushort(__shfl_down_sync(All, v, 1));
            xor[lane] = __half_as_ushort(__shfl_xor_sync(All, v, 1));
            subIdx[lane] = __half_as_ushort(__shfl_sync(All, v, 2, 8));
            var special = __ushort_as_half(lane == 1 ? (ushort)0x7D01 : (ushort)0x8000);
            nanXor[lane] = __half_as_ushort(__shfl_xor_sync(All, special, 1));
        });

        Assert.All(idx, bits => Assert.Equal((ushort)0x4500, bits));
        Assert.Equal((ushort)0x0000, up[0]);
        Assert.Equal((ushort)0x3C00, up[2]);
        Assert.Equal((ushort)0x4FC0, down[31]);
        Assert.Equal((ushort)0x3C00, down[0]);
        Assert.Equal((ushort)0x3C00, xor[0]);
        Assert.Equal((ushort)0x7D01, nanXor[0]);
        Assert.Equal((ushort)0x8000, nanXor[1]);
        Assert.Equal(__half_as_ushort((Half)2), subIdx[0]);
        Assert.Equal(__half_as_ushort((Half)10), subIdx[8]);
    }

    [Fact]
    public void BFloat16ShufflesMatchWarpRowsAndPreserveBits()
    {
        var idx = new ushort[32];
        var up = new ushort[32];
        var down = new ushort[32];
        var xor = new ushort[32];
        var nanXor = new ushort[32];
        var subDown = new ushort[32];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            var v = (BFloat16)lane;
            idx[lane] = __bfloat16_as_ushort(__shfl_sync(All, v, 5));
            up[lane] = __bfloat16_as_ushort(__shfl_up_sync(All, v, 1));
            down[lane] = __bfloat16_as_ushort(__shfl_down_sync(All, v, 1));
            xor[lane] = __bfloat16_as_ushort(__shfl_xor_sync(All, v, 1));
            subDown[lane] = __bfloat16_as_ushort(__shfl_down_sync(All, v, 2, 8));
            var special = __ushort_as_bfloat16(lane == 1 ? (ushort)0x7F81 : (ushort)0x8000);
            nanXor[lane] = __bfloat16_as_ushort(__shfl_xor_sync(All, special, 1));
        });

        Assert.All(idx, bits => Assert.Equal(__bfloat16_as_ushort((BFloat16)5), bits));
        Assert.Equal((ushort)0x0000, up[0]);
        Assert.Equal(__bfloat16_as_ushort((BFloat16)31), down[31]);
        Assert.Equal((ushort)0x3F80, xor[0]);
        Assert.Equal((ushort)0x7F81, nanXor[0]);
        Assert.Equal((ushort)0x8000, nanXor[1]);
        Assert.Equal(__bfloat16_as_ushort((BFloat16)7), subDown[7]);
        Assert.Equal(__bfloat16_as_ushort((BFloat16)2), subDown[0]);
    }

    [Fact]
    public void PairShufflesPreserveBothLanesAndBits()
    {
        var hIdx = new (ushort X, ushort Y)[32];
        var hUp = new (ushort X, ushort Y)[32];
        var hDown = new (ushort X, ushort Y)[32];
        var hXor = new (ushort X, ushort Y)[32];
        var bIdx = new (ushort X, ushort Y)[32];
        var bUp = new (ushort X, ushort Y)[32];
        var bDown = new (ushort X, ushort Y)[32];
        var bXor = new (ushort X, ushort Y)[32];

        launch(1, 32, () =>
        {
            var lane = (int)threadIdx.x;
            var hv = new Half2(__ushort_as_half((ushort)(0x7D00 | lane)), __ushort_as_half((ushort)(0x8000 | lane)));
            var bv = new BFloat16x2(__ushort_as_bfloat16((ushort)(0x7F80 | lane)), __ushort_as_bfloat16((ushort)(0x8000 | lane)));
            hIdx[lane] = PairBits(__shfl_sync(All, hv, 3, 8));
            hUp[lane] = PairBits(__shfl_up_sync(All, hv, 1, 8));
            hDown[lane] = PairBits(__shfl_down_sync(All, hv, 1, 8));
            hXor[lane] = PairBits(__shfl_xor_sync(All, hv, 1, 8));
            bIdx[lane] = PairBits(__shfl_sync(All, bv, 3, 8));
            bUp[lane] = PairBits(__shfl_up_sync(All, bv, 1, 8));
            bDown[lane] = PairBits(__shfl_down_sync(All, bv, 1, 8));
            bXor[lane] = PairBits(__shfl_xor_sync(All, bv, 1, 8));
        });

        Assert.Equal(((ushort)0x7D03, (ushort)0x8003), hIdx[0]);
        Assert.Equal(((ushort)0x7D0B, (ushort)0x800B), hIdx[8]);
        Assert.Equal(((ushort)0x7D00, (ushort)0x8000), hUp[0]);
        Assert.Equal(((ushort)0x7D07, (ushort)0x8007), hDown[7]);
        Assert.Equal(((ushort)0x7D01, (ushort)0x8001), hXor[0]);
        Assert.Equal(((ushort)0x7F83, (ushort)0x8003), bIdx[0]);
        Assert.Equal(((ushort)0x7F8B, (ushort)0x800B), bIdx[8]);
        Assert.Equal(((ushort)0x7F80, (ushort)0x8000), bUp[0]);
        Assert.Equal(((ushort)0x7F87, (ushort)0x8007), bDown[7]);
        Assert.Equal(((ushort)0x7F81, (ushort)0x8001), bXor[0]);
    }

    [Fact]
    public void ShuffleInactiveLaneInvalidWidthAndTypeMismatchFollowWarpRules()
    {
        ushort inactiveHalf = 0;
        ushort inactiveBf = 0;
        (ushort, ushort) inactiveH2 = default;
        (ushort, ushort) inactiveB2 = default;

        launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                inactiveHalf = __half_as_ushort(__shfl_sync(0b01u, __ushort_as_half(0x3C00), 1));
                inactiveBf = __bfloat16_as_ushort(__shfl_sync(0b01u, __ushort_as_bfloat16(0x3F80), 1));
                inactiveH2 = PairBits(__shfl_sync(0b01u, new Half2(__ushort_as_half(1), __ushort_as_half(2)), 1));
                inactiveB2 = PairBits(__shfl_sync(0b01u, new BFloat16x2(__ushort_as_bfloat16(1), __ushort_as_bfloat16(2)), 1));
            }
        });

        Assert.Equal((ushort)0xFFFF, inactiveHalf);
        Assert.Equal((ushort)0xFFFF, inactiveBf);
        Assert.Equal(((ushort)0xFFFF, (ushort)0xFFFF), inactiveH2);
        Assert.Equal(((ushort)0xFFFF, (ushort)0xFFFF), inactiveB2);

        Assert.Throws<InvalidOperationException>(() => launch(1, 1, () => _ = __shfl_sync(1u, Half.One, 0, 3)));
        Assert.Throws<InvalidOperationException>(() => launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                _ = __shfl_sync(0b11u, Half.One, 0);
            }
            else
            {
                _ = __shfl_sync(0b11u, (BFloat16)1, 0);
            }
        }));
    }

    [Fact]
    public void LoadsStopAfterAnotherThreadFailsTheLaunch()
    {
        Assert.Throws<InvalidOperationException>(() => launch(1, 2, () =>
        {
            if (threadIdx.x == 0)
            {
                throw new InvalidOperationException("boom");
            }

            var cell = Half.One;
            var pair = new Half2(Half.One, Half.One);
            var bf = (BFloat16)1;
            var bf2 = new BFloat16x2(bf, bf);
            SpinWait.SpinUntil(() =>
            {
                _ = __ldg(ref cell);
                _ = __ldcv(ref pair);
                _ = __ldg(ref bf);
                _ = __ldcv(ref bf2);
                return false;
            });
        }));
    }

    [Fact]
    public void ReflectionFindsAll72MemoryAndShuffleOverloads()
    {
        var methods = typeof(CudaCalls).GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
            .Select(m => (Attr: m.GetCustomAttribute<CudaNameAttribute>()?.Name, Return: m.ReturnType, Params: m.GetParameters().Select(p => p.ParameterType).ToArray()))
            .ToList();

        var count = 0;
        foreach (var type in new[] { typeof(Half), typeof(Half2), typeof(BFloat16), typeof(BFloat16x2) })
        {
            foreach (var name in new[] { "__ldg", "__ldcg", "__ldca", "__ldcs", "__ldlu", "__ldcv" })
            {
                Assert.Contains(methods, m => string.Equals(m.Attr, name, StringComparison.Ordinal) && m.Return == type && m.Params.SequenceEqual([type.MakeByRefType()]));
                count++;
            }

            foreach (var name in new[] { "__stwb", "__stcg", "__stcs", "__stwt" })
            {
                Assert.Contains(methods, m => string.Equals(m.Attr, name, StringComparison.Ordinal) && m.Return == typeof(void) && m.Params.SequenceEqual([type.MakeByRefType(), type]));
                count++;
            }

            foreach (var (name, third) in new[] { ("__shfl_sync", typeof(int)), ("__shfl_up_sync", typeof(uint)), ("__shfl_down_sync", typeof(uint)), ("__shfl_xor_sync", typeof(int)) })
            {
                Assert.Contains(methods, m => string.Equals(m.Attr, name, StringComparison.Ordinal) && m.Return == type && m.Params.SequenceEqual([typeof(uint), type, third]));
                Assert.Contains(methods, m => string.Equals(m.Attr, name, StringComparison.Ordinal) && m.Return == type && m.Params.SequenceEqual([typeof(uint), type, third, typeof(int)]));
                count += 2;
            }
        }

        Assert.Equal(72, count);
    }

    private static (ushort X, ushort Y) PairBits(Half2 p) => (__half_as_ushort(p.x), __half_as_ushort(p.y));

    private static (ushort X, ushort Y) PairBits(BFloat16x2 p) => (__bfloat16_as_ushort(p.x), __bfloat16_as_ushort(p.y));

    private static Load<Half>[] HalfLoads() => [__ldg, __ldcg, __ldca, __ldcs, __ldlu, __ldcv];

    private static Store<Half>[] HalfStores() => [__stwb, __stcg, __stcs, __stwt];

    private static Load<Half2>[] Half2Loads() => [__ldg, __ldcg, __ldca, __ldcs, __ldlu, __ldcv];

    private static Store<Half2>[] Half2Stores() => [__stwb, __stcg, __stcs, __stwt];

    private static Load<BFloat16>[] Bf16Loads() => [__ldg, __ldcg, __ldca, __ldcs, __ldlu, __ldcv];

    private static Store<BFloat16>[] Bf16Stores() => [__stwb, __stcg, __stcs, __stwt];

    private static Load<BFloat16x2>[] Bf16x2Loads() => [__ldg, __ldcg, __ldca, __ldcs, __ldlu, __ldcv];

    private static Store<BFloat16x2>[] Bf16x2Stores() => [__stwb, __stcg, __stcs, __stwt];
}
