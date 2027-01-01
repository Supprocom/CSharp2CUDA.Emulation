using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
using static Supprocom.CSharp2CUDA.Functions.Tests.Reference;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class AtomicBuiltinTests
{
    [Fact]
    public void Atomic128ExchangeAndCompareExchangeWorkOnUInt128AndDouble2()
    {
        var raw = new UInt128(0x1111_2222_3333_4444UL, 0x5555_6666_7777_8888UL);
        var next = new UInt128(0xAAAA_BBBB_CCCC_DDDDUL, 0xEEEE_FFFF_0000_1111UL);

        Assert.Equal(raw, atomicExch(ref raw, next));
        Assert.Equal(next, raw);
        Assert.Equal(next, atomicExch_block(ref raw, UInt128.Zero));
        Assert.Equal(UInt128.Zero, raw);

        var pair = new double2 { x = double.NaN, y = -0.0 };
        var sameBits = new double2 { x = double.NaN, y = -0.0 };
        var wrongSign = new double2 { x = double.NaN, y = 0.0 };
        var target = new double2 { x = 3.5, y = -7.25 };

        Assert.Equal(pair, atomicCAS(ref pair, wrongSign, target));
        Assert.Equal(BitConverter.DoubleToInt64Bits(-0.0), BitConverter.DoubleToInt64Bits(pair.y));
        Assert.Equal(sameBits, atomicCAS_block(ref pair, sameBits, target));
        Assert.Equal(target, pair);
    }

    [Fact]
    public void Atomic128RejectsNon16ByteType()
    {
        Assert.Throws<ArgumentException>(() =>
        {
            var value = 1;
            _ = atomicExch<int>(ref value, 2);
        });
        Assert.Throws<ArgumentException>(() =>
        {
            var value = 1;
            _ = atomicExch_block<int>(ref value, 2);
        });
        Assert.Throws<ArgumentException>(() =>
        {
            var value = 1UL;
            _ = atomicCAS<ulong>(ref value, 1UL, 2UL);
        });
        Assert.Throws<ArgumentException>(() =>
        {
            var value = new int3 { x = 1, y = 2, z = 3 };
            _ = atomicCAS_block(ref value, value, new int3());
        });
    }

    [Fact]
    public void Atomic128HasNoLostUpdatesUnderContention()
    {
        var counter = UInt128.Zero;
        var pair = new double2 { x = 0.0, y = 0.0 };
        var torn = 0;

        launch(2, 32, () =>
        {
            for (var i = 0; i < 64; i++)
            {
                var current = __nv_atomic_load_n(ref counter, __NV_ATOMIC_RELAXED);
                while (true)
                {
                    var found = atomicCAS(ref counter, current, current + 1);
                    if (found == current)
                    {
                        break;
                    }

                    current = found;
                }

                var tag = (double)((blockIdx.x * 1000) + (threadIdx.x * 10) + (uint)i);
                var prev = atomicExch(ref pair, new double2 { x = tag, y = tag });
                if (prev.x != prev.y)
                {
                    atomicAdd(ref torn, 1);
                }
            }
        });

        Assert.Equal(new UInt128(0UL, 2UL * 32UL * 64UL), counter);
        Assert.Equal(0, torn);
    }

    [Fact]
    public void Atomic128BlockOverloadsSerializeUnderContention()
    {
        var counter = UInt128.Zero;
        var slot = new UInt128(0UL, 0UL);
        var seenSum = 0UL;

        launch(2, 32, () =>
        {
            var id = (ulong)((blockIdx.x * blockDim.x) + threadIdx.x + 1);
            var previous = atomicExch_block(ref slot, new UInt128(id, id));
            atomicAdd(ref seenSum, (ulong)previous);

            var current = __nv_atomic_load_n(ref counter, __NV_ATOMIC_RELAXED);
            while (true)
            {
                var found = atomicCAS_block(ref counter, current, current + 1);
                if (found == current)
                {
                    break;
                }

                current = found;
            }
        });

        var totalThreads = 2UL * 32UL;
        Assert.Equal(new UInt128(0UL, totalThreads), counter);
        Assert.Equal(totalThreads * (totalThreads + 1) / 2, seenSum + (ulong)slot);
    }

    [Theory]
    [InlineData(0x0000_0000u, (ushort)0x0000)]
    [InlineData(0x8000_0000u, (ushort)0x8000)]
    [InlineData(0x7F80_0000u, (ushort)0x7F80)]
    [InlineData(0xFF80_0000u, (ushort)0xFF80)]
    [InlineData(0x3F80_8000u, (ushort)0x3F80)]
    [InlineData(0x3F81_8000u, (ushort)0x3F82)]
    [InlineData(0x3F80_8001u, (ushort)0x3F81)]
    [InlineData(0x3F81_7FFFu, (ushort)0x3F81)]
    [InlineData(0x7F7F_FFFFu, (ushort)0x7F80)]
    [InlineData(0xFF7F_FFFFu, (ushort)0xFF80)]
    [InlineData(0x007F_8000u, (ushort)0x0080)]
    [InlineData(0x0000_7FFFu, (ushort)0x0000)]
    public void BFloat16ConversionRoundsNearestEvenAndPreservesSpecials(uint inputBits, ushort expectedBits)
    {
        var converted = __float2bfloat16(BitConverter.UInt32BitsToSingle(inputBits));
        Assert.Equal(expectedBits, converted.Bits);
        Same(
            BitConverter.UInt32BitsToSingle((uint)expectedBits << 16),
            __bfloat162float(converted));
    }

    [Fact]
    public void BFloat16ConversionHandlesNaN()
    {
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16(float.NaN))));
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16(BitConverter.UInt32BitsToSingle(0x7F80_0001u)))));
        Assert.True(float.IsNaN(__bfloat162float(__float2bfloat16(BitConverter.UInt32BitsToSingle(0xFFFF_FFFFu)))));
    }

    [Fact]
    public void HalfAndHalf2AtomicAddWorkSingleThreadAndPerLane()
    {
        var scalar = (Half)1.5f;
        Assert.Equal(BitConverter.HalfToUInt16Bits((Half)1.5f), BitConverter.HalfToUInt16Bits(atomicAdd(ref scalar, (Half)2.25f)));
        Assert.Equal(BitConverter.HalfToUInt16Bits((Half)3.75f), BitConverter.HalfToUInt16Bits(atomicAdd_block(ref scalar, (Half)(-0.5f))));
        Assert.Equal(BitConverter.HalfToUInt16Bits((Half)3.25f), BitConverter.HalfToUInt16Bits(atomicAdd_system(ref scalar, (Half)0.25f)));
        Assert.Equal((Half)3.5f, scalar);

        var pair = new Half2 { x = (Half)1.0f, y = (Half)2.0f };
        var old1 = atomicAdd(ref pair, new Half2 { x = (Half)0.5f, y = (Half)(-1.0f) });
        Assert.Equal(new Half2 { x = (Half)1.0f, y = (Half)2.0f }, old1);
        Assert.Equal(new Half2 { x = (Half)1.5f, y = (Half)1.0f }, atomicAdd_block(ref pair, new Half2 { x = (Half)2.0f, y = (Half)3.0f }));
        Assert.Equal(new Half2 { x = (Half)3.5f, y = (Half)4.0f }, atomicAdd_system(ref pair, new Half2 { x = (Half)0.5f, y = (Half)1.0f }));
        Assert.Equal(new Half2 { x = (Half)4.0f, y = (Half)5.0f }, pair);
    }

    [Fact]
    public void BFloat16AndBFloat16x2AtomicAddWorkSingleThreadAndPerLane()
    {
        var scalar = __float2bfloat16(1.5f);
        Assert.Equal(1.5f, __bfloat162float(atomicAdd(ref scalar, __float2bfloat16(2.5f))));
        Assert.Equal(4.0f, __bfloat162float(atomicAdd_block(ref scalar, __float2bfloat16(-1.0f))));
        Assert.Equal(3.0f, __bfloat162float(atomicAdd_system(ref scalar, __float2bfloat16(0.5f))));
        Assert.Equal(3.5f, __bfloat162float(scalar));

        var pair = new BFloat16x2 { x = __float2bfloat16(1.0f), y = __float2bfloat16(2.0f) };
        var old1 = atomicAdd(ref pair, new BFloat16x2 { x = __float2bfloat16(3.0f), y = __float2bfloat16(4.0f) });
        Assert.Equal((1.0f, 2.0f), (__bfloat162float(old1.x), __bfloat162float(old1.y)));
        var old2 = atomicAdd_block(ref pair, new BFloat16x2 { x = __float2bfloat16(0.5f), y = __float2bfloat16(-2.0f) });
        Assert.Equal((4.0f, 6.0f), (__bfloat162float(old2.x), __bfloat162float(old2.y)));
        var old3 = atomicAdd_system(ref pair, new BFloat16x2 { x = __float2bfloat16(1.5f), y = __float2bfloat16(1.0f) });
        Assert.Equal((4.5f, 4.0f), (__bfloat162float(old3.x), __bfloat162float(old3.y)));
        Assert.Equal((6.0f, 5.0f), (__bfloat162float(pair.x), __bfloat162float(pair.y)));
    }

    [Fact]
    public void HalfAndBFloat16AtomicAddHaveNoLostUpdatesUnderContention()
    {
        var halfSum = (Half)0f;
        var halfPair = new Half2 { x = (Half)0f, y = (Half)0f };
        var bfSum = __float2bfloat16(0f);
        var bfPair = new BFloat16x2 { x = __float2bfloat16(0f), y = __float2bfloat16(0f) };

        launch(2, 16, () =>
        {
            for (var i = 0; i < 4; i++)
            {
                atomicAdd(ref halfSum, (Half)1f);
                atomicAdd(ref halfPair, new Half2 { x = (Half)1f, y = (Half)0.5f });
                atomicAdd(ref bfSum, __float2bfloat16(1f));
                atomicAdd(ref bfPair, new BFloat16x2 { x = __float2bfloat16(1f), y = __float2bfloat16(0.5f) });
            }
        });

        Assert.Equal((Half)128f, halfSum);
        Assert.Equal(new Half2 { x = (Half)128f, y = (Half)64f }, halfPair);
        Assert.Equal(128f, __bfloat162float(bfSum));
        Assert.Equal((128f, 64f), (__bfloat162float(bfPair.x), __bfloat162float(bfPair.y)));
    }

    [Fact]
    public void BuiltinConstantsMatchCudaEnumValues()
    {
        Assert.Equal(0, __NV_ATOMIC_RELAXED);
        Assert.Equal(1, __NV_ATOMIC_CONSUME);
        Assert.Equal(2, __NV_ATOMIC_ACQUIRE);
        Assert.Equal(3, __NV_ATOMIC_RELEASE);
        Assert.Equal(4, __NV_ATOMIC_ACQ_REL);
        Assert.Equal(5, __NV_ATOMIC_SEQ_CST);

        Assert.Equal(0, __NV_THREAD_SCOPE_THREAD);
        Assert.Equal(1, __NV_THREAD_SCOPE_BLOCK);
        Assert.Equal(2, __NV_THREAD_SCOPE_CLUSTER);
        Assert.Equal(3, __NV_THREAD_SCOPE_DEVICE);
        Assert.Equal(4, __NV_THREAD_SCOPE_SYSTEM);
    }

    [Fact]
    public void BuiltinLoadAndStoreWorkForAllSupportedWidths()
    {
        byte b = 0;
        byte bv = 0x5A;
        __nv_atomic_store(ref b, ref bv, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_BLOCK);
        __nv_atomic_load(ref b, out var br, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_BLOCK);
        Assert.Equal((byte)0x5A, br);

        ushort s = 0;
        __nv_atomic_store_n(ref s, (ushort)0x1234, __NV_ATOMIC_SEQ_CST);
        Assert.Equal((ushort)0x1234, __nv_atomic_load_n(ref s, __NV_ATOMIC_SEQ_CST));

        var u = 0U;
        __nv_atomic_store_n(ref u, 0xDEAD_BEEFU, __NV_ATOMIC_RELAXED);
        Assert.Equal(0xDEAD_BEEFU, __nv_atomic_load_n(ref u, __NV_ATOMIC_CONSUME));

        var ul = 0UL;
        __nv_atomic_store_n(ref ul, 0x0123_4567_89AB_CDEFUL, __NV_ATOMIC_SEQ_CST);
        Assert.Equal(0x0123_4567_89AB_CDEFUL, __nv_atomic_load_n(ref ul, __NV_ATOMIC_SEQ_CST));

        var wide = UInt128.Zero;
        var expected = new UInt128(0x1122_3344_5566_7788UL, 0x99AA_BBCC_DDEE_FF00UL);
        __nv_atomic_store_n(ref wide, expected, __NV_ATOMIC_SEQ_CST);
        Assert.Equal(expected, __nv_atomic_load_n(ref wide, __NV_ATOMIC_ACQUIRE));

        Assert.Throws<NotSupportedException>(() =>
        {
            var three = new int3 { x = 1, y = 2, z = 3 };
            _ = __nv_atomic_load_n(ref three, __NV_ATOMIC_RELAXED);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            var three = new int3 { x = 1, y = 2, z = 3 };
            __nv_atomic_store_n(ref three, three, __NV_ATOMIC_RELAXED);
        });
    }

    [Theory]
    [InlineData(__NV_ATOMIC_RELEASE)]
    [InlineData(__NV_ATOMIC_ACQ_REL)]
    [InlineData(-1)]
    [InlineData(6)]
    public void BuiltinLoadRejectsDisallowedOrder(int order)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            var value = 1;
            _ = __nv_atomic_load_n(ref value, order);
        });
    }

    [Theory]
    [InlineData(__NV_ATOMIC_CONSUME)]
    [InlineData(__NV_ATOMIC_ACQUIRE)]
    [InlineData(__NV_ATOMIC_ACQ_REL)]
    [InlineData(-1)]
    [InlineData(6)]
    public void BuiltinStoreRejectsDisallowedOrder(int order)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            var value = 1;
            __nv_atomic_store_n(ref value, 2, order);
        });
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(5)]
    public void BuiltinRejectsInvalidScope(int scope)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            var value = 1;
            _ = __nv_atomic_fetch_add(ref value, 1, __NV_ATOMIC_RELAXED, scope);
        });
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            __nv_atomic_thread_fence(__NV_ATOMIC_SEQ_CST, scope));
    }

    [Fact]
    public void BuiltinExchangeWorksFor4And8And16Bytes()
    {
        var i = 10;
        var nextI = 20;
        __nv_atomic_exchange(ref i, ref nextI, out var oldI, __NV_ATOMIC_ACQ_REL);
        Assert.Equal((10, 20), (oldI, i));

        var d = 1.5;
        var nextD = -2.5;
        __nv_atomic_exchange(ref d, ref nextD, out var oldD, __NV_ATOMIC_SEQ_CST);
        Assert.Equal((1.5, -2.5), (oldD, d));

        var ul = 3UL;
        Assert.Equal(3UL, __nv_atomic_exchange_n(ref ul, 4UL, __NV_ATOMIC_SEQ_CST));
        Assert.Equal(4UL, ul);

        var pair = new double2 { x = 1.0, y = 2.0 };
        var nextPair = new double2 { x = 3.0, y = 4.0 };
        __nv_atomic_exchange(ref pair, ref nextPair, out var oldPair, __NV_ATOMIC_RELEASE);
        Assert.Equal(new double2 { x = 1.0, y = 2.0 }, oldPair);
        Assert.Equal(new double2 { x = 3.0, y = 4.0 }, pair);

        Assert.Throws<NotSupportedException>(() =>
        {
            ushort s = 1;
            _ = __nv_atomic_exchange_n(ref s, (ushort)2, __NV_ATOMIC_RELAXED);
        });
    }

    [Fact]
    public void OnlyTheFormsWithoutNTakeTypesThatAreNotIntegral()
    {
        var d = 1.5;
        var next = -2.5;
        var error = Assert.Throws<NotSupportedException>(() =>
        {
            var x = 1.5;
            _ = __nv_atomic_load_n(ref x, __NV_ATOMIC_RELAXED);
        });
        Assert.Equal("__nv_atomic_load_n accepts integral types only, not System.Double. Use __nv_atomic_load.", error.Message);
        Assert.Throws<NotSupportedException>(() =>
        {
            var x = 1.5f;
            __nv_atomic_store_n(ref x, 2f, __NV_ATOMIC_RELAXED);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            var x = 1.5;
            _ = __nv_atomic_exchange_n(ref x, 2.0, __NV_ATOMIC_RELAXED);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            var x = new int2 { x = 1, y = 2 };
            var expected = x;
            _ = __nv_atomic_compare_exchange_n(ref x, ref expected, x, false, __NV_ATOMIC_RELAXED, __NV_ATOMIC_RELAXED);
        });

        __nv_atomic_store(ref d, ref next, __NV_ATOMIC_RELAXED);
        __nv_atomic_load(ref d, out var loaded, __NV_ATOMIC_RELAXED);
        Assert.Equal(-2.5, loaded);

        var flag = false;
        __nv_atomic_store_n(ref flag, true, __NV_ATOMIC_RELAXED);
        Assert.True(__nv_atomic_load_n(ref flag, __NV_ATOMIC_RELAXED));
    }

    [Fact]
    public void BuiltinCompareExchangeWorksFor2And4And8And16Bytes()
    {
        ushort s = 7;
        ushort expS = 9;
        Assert.False(__nv_atomic_compare_exchange_n(ref s, ref expS, (ushort)12, true, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_ACQUIRE));
        Assert.Equal((ushort)7, expS);
        Assert.True(__nv_atomic_compare_exchange_n(ref s, ref expS, (ushort)12, false, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_ACQUIRE));
        Assert.Equal((ushort)12, s);

        var f = float.NaN;
        var expF = 0f;
        var desF = 3f;
        Assert.False(__nv_atomic_compare_exchange(ref f, ref expF, ref desF, false, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_RELAXED));
        Assert.True(float.IsNaN(expF));
        Assert.True(__nv_atomic_compare_exchange(ref f, ref expF, ref desF, true, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_RELAXED));
        Assert.Equal(3f, f);

        var ul = 5UL;
        var expUl = 5UL;
        Assert.True(__nv_atomic_compare_exchange_n(ref ul, ref expUl, 9UL, false, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_RELAXED));
        Assert.Equal(9UL, ul);

        var w = new UInt128(1UL, 2UL);
        var expW = new UInt128(1UL, 3UL);
        Assert.False(__nv_atomic_compare_exchange_n(ref w, ref expW, new UInt128(4UL, 5UL), false, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_RELAXED));
        Assert.Equal(new UInt128(1UL, 2UL), expW);
        Assert.True(__nv_atomic_compare_exchange_n(ref w, ref expW, new UInt128(4UL, 5UL), false, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_RELAXED));
        Assert.Equal(new UInt128(4UL, 5UL), w);

        Assert.Throws<NotSupportedException>(() =>
        {
            byte b = 1;
            byte exp = 1;
            _ = __nv_atomic_compare_exchange_n(ref b, ref exp, (byte)2, false, __NV_ATOMIC_RELAXED, __NV_ATOMIC_RELAXED);
        });
    }

    [Fact]
    public void BuiltinFetchAddSubHonorIntegerAndFloatFtzSemantics()
    {
        var i = 10;
        Assert.Equal(10, __nv_atomic_fetch_add(ref i, 5, __NV_ATOMIC_SEQ_CST));
        __nv_atomic_add(ref i, 3, __NV_ATOMIC_RELAXED);
        Assert.Equal(18, __nv_atomic_fetch_sub(ref i, 4, __NV_ATOMIC_ACQ_REL));
        __nv_atomic_sub(ref i, 2, __NV_ATOMIC_RELEASE);
        Assert.Equal(12, i);

        var u = 1U;
        Assert.Equal(1U, __nv_atomic_fetch_add(ref u, 2U, __NV_ATOMIC_RELAXED));
        Assert.Equal(3U, __nv_atomic_fetch_sub(ref u, 5U, __NV_ATOMIC_RELAXED));
        Assert.Equal(unchecked(3U - 5U), u);

        var ul = 1UL;
        Assert.Equal(1UL, __nv_atomic_fetch_sub(ref ul, 3UL, __NV_ATOMIC_RELAXED));
        Assert.Equal(unchecked(1UL - 3UL), ul);

        var d = 1e-320;
        Same(1e-320, __nv_atomic_fetch_add(ref d, 1e-320, __NV_ATOMIC_RELAXED));
        Same(2e-320, __nv_atomic_fetch_sub(ref d, 1e-320, __NV_ATOMIC_RELAXED));
        Same(1e-320, d);

        var global = 1e-40f;
        var seen = (SharedAdd: 0f, SharedSub: 0f, GlobalAdd: 0f, GlobalSub: 0f);
        launch(1, 1, () =>
        {
            var sh = sharedArray<float>("sh", 1);
            sh[0] = 1e-40f;
            _ = __nv_atomic_fetch_add(ref sh[0], 1e-40f, __NV_ATOMIC_RELAXED);
            var afterAdd = sh[0];
            _ = __nv_atomic_fetch_sub(ref sh[0], 1e-40f, __NV_ATOMIC_RELAXED);
            var afterSub = sh[0];
            _ = __nv_atomic_fetch_add(ref global, 1e-40f, __NV_ATOMIC_RELAXED);
            var gAdd = global;
            global = 1e-40f;
            _ = __nv_atomic_fetch_sub(ref global, 1e-40f, __NV_ATOMIC_RELAXED);
            seen = (afterAdd, afterSub, gAdd, global);
        });

        Same(1e-40f + 1e-40f, seen.SharedAdd);
        Same((1e-40f + 1e-40f) - 1e-40f, seen.SharedSub);
        Same(0f, seen.GlobalAdd);
        Same(0f, seen.GlobalSub);
    }

    [Fact]
    public void BuiltinBitwiseAndMinMaxWorkFor32And64BitSignedAndUnsigned()
    {
        var i = 0b1100;
        Assert.Equal(0b1100, __nv_atomic_fetch_and(ref i, 0b1010, __NV_ATOMIC_RELAXED));
        __nv_atomic_and(ref i, 0b1111, __NV_ATOMIC_RELAXED);
        Assert.Equal(0b1000, __nv_atomic_fetch_or(ref i, 0b0011, __NV_ATOMIC_RELAXED));
        __nv_atomic_or(ref i, 0b0100, __NV_ATOMIC_RELAXED);
        Assert.Equal(0b1111, __nv_atomic_fetch_xor(ref i, 0b0101, __NV_ATOMIC_RELAXED));
        __nv_atomic_xor(ref i, 0b0010, __NV_ATOMIC_RELAXED);
        Assert.Equal(0b1000, i);

        var l = -5L;
        Assert.Equal(-5L, __nv_atomic_fetch_and(ref l, -1L, __NV_ATOMIC_RELAXED));
        Assert.Equal(-5L, __nv_atomic_fetch_or(ref l, 1L, __NV_ATOMIC_RELAXED));
        Assert.Equal(-5L, __nv_atomic_fetch_xor(ref l, 1L, __NV_ATOMIC_RELAXED));
        Assert.Equal(-6L, l);
        Assert.Equal(-6L, __nv_atomic_fetch_min(ref l, -10L, __NV_ATOMIC_RELAXED));
        __nv_atomic_min(ref l, -2L, __NV_ATOMIC_RELAXED);
        Assert.Equal(-10L, __nv_atomic_fetch_max(ref l, 7L, __NV_ATOMIC_RELAXED));
        __nv_atomic_max(ref l, 3L, __NV_ATOMIC_RELAXED);
        Assert.Equal(7L, l);

        var u = 10U;
        Assert.Equal(10U, __nv_atomic_fetch_and(ref u, 0b1110U, __NV_ATOMIC_RELAXED));
        Assert.Equal(10U, __nv_atomic_fetch_or(ref u, 1U, __NV_ATOMIC_RELAXED));
        Assert.Equal(11U, __nv_atomic_fetch_xor(ref u, 1U, __NV_ATOMIC_RELAXED));
        Assert.Equal(10U, __nv_atomic_fetch_min(ref u, 3U, __NV_ATOMIC_RELAXED));
        Assert.Equal(3U, __nv_atomic_fetch_max(ref u, 20U, __NV_ATOMIC_RELAXED));
        Assert.Equal(20U, u);

        var ul = 0xFFFF_FFFF_FFFF_FFF0UL;
        Assert.Equal(0xFFFF_FFFF_FFFF_FFF0UL, __nv_atomic_fetch_and(ref ul, 0xFFFF_FFFF_FFFF_FFF0UL, __NV_ATOMIC_RELAXED));
        Assert.Equal(0xFFFF_FFFF_FFFF_FFF0UL, __nv_atomic_fetch_or(ref ul, 0UL, __NV_ATOMIC_RELAXED));
        Assert.Equal(0xFFFF_FFFF_FFFF_FFF0UL, __nv_atomic_fetch_xor(ref ul, 0UL, __NV_ATOMIC_RELAXED));
        Assert.Equal(0xFFFF_FFFF_FFFF_FFF0UL, __nv_atomic_fetch_max(ref ul, 5UL, __NV_ATOMIC_RELAXED));
        Assert.Equal(0xFFFF_FFFF_FFFF_FFF0UL, __nv_atomic_fetch_min(ref ul, 5UL, __NV_ATOMIC_RELAXED));
        Assert.Equal(5UL, ul);
    }

    [Fact]
    public void BuiltinFenceAndContentionUnderLaunch()
    {
        __nv_atomic_thread_fence(__NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_THREAD);
        __nv_atomic_thread_fence(__NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_SYSTEM);
        Assert.Throws<ArgumentOutOfRangeException>(() => __nv_atomic_thread_fence(99));

        var sum = 0;
        var addVoid = 0;
        var casCount = 0;
        var last = 0;
        launch(2, 32, () =>
        {
            for (var i = 0; i < 100; i++)
            {
                _ = __nv_atomic_fetch_add(ref sum, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
                __nv_atomic_add(ref addVoid, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_SYSTEM);
                var expected = __nv_atomic_load_n(ref casCount, __NV_ATOMIC_ACQUIRE);
                while (!__nv_atomic_compare_exchange_n(ref casCount, ref expected, expected + 1, true, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_ACQUIRE))
                {
                }

                __nv_atomic_thread_fence(__NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_BLOCK);
                _ = __nv_atomic_exchange_n(ref last, i, __NV_ATOMIC_RELEASE);
            }
        });

        Assert.Equal(2 * 32 * 100, sum);
        Assert.Equal(2 * 32 * 100, addVoid);
        Assert.Equal(2 * 32 * 100, casCount);
        Assert.InRange(last, 0, 99);
    }

    [Fact]
    public void CudaAtomicRefLoadStoreExchangeAndCompareExchangeWork()
    {
        var value = 10;
        var r = new CudaAtomicRef<int>(ref value, __NV_THREAD_SCOPE_DEVICE);
        r.store(25, __NV_ATOMIC_RELEASE);
        Assert.Equal(25, r.load(__NV_ATOMIC_ACQUIRE));
        Assert.Equal(25, r.exchange(40));

        var expected = 99;
        Assert.False(r.compare_exchange_weak(ref expected, 50, __NV_ATOMIC_RELEASE));
        Assert.Equal(40, expected);
        Assert.True(r.compare_exchange_weak(ref expected, 50, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_ACQUIRE));
        Assert.Equal(50, r.load());

        expected = 50;
        Assert.True(r.compare_exchange_strong(ref expected, 70, __NV_ATOMIC_RELEASE));
        expected = 1;
        Assert.False(r.compare_exchange_strong(ref expected, 80, __NV_ATOMIC_SEQ_CST, __NV_ATOMIC_RELAXED));
        Assert.Equal(70, expected);

        var wide = new double2 { x = 1.0, y = 2.0 };
        var rw = new CudaAtomicRef<double2>(ref wide);
        Assert.Equal(wide, rw.exchange(new double2 { x = 3.0, y = 4.0 }));
        Assert.Equal(new double2 { x = 3.0, y = 4.0 }, rw.load());
    }

    [Fact]
    public void CudaAtomicRefArithmeticAndBitwiseWork()
    {
        var l = long.MaxValue;
        var rl = new CudaAtomicRef<long>(ref l);
        Assert.Equal(long.MaxValue, rl.fetch_add(1L));
        Assert.Equal(long.MinValue, rl.load());
        Assert.Equal(long.MinValue, rl.fetch_sub(long.MinValue));
        Assert.Equal(0L, rl.load());

        var i = 6;
        var ri = new CudaAtomicRef<int>(ref i);
        Assert.Equal(6, ri.fetch_and(3));
        Assert.Equal(2, ri.fetch_or(8));
        Assert.Equal(10, ri.fetch_xor(3));
        Assert.Equal(9, ri.fetch_min(4));
        Assert.Equal(4, ri.fetch_max(12));
        Assert.Equal(12, ri.load());

        var h = (Half)2.0f;
        var rh = new CudaAtomicRef<Half>(ref h);
        Assert.Equal((Half)2.0f, rh.fetch_add((Half)1.5f));
        Assert.Equal((Half)3.5f, rh.fetch_sub((Half)0.5f));
        Assert.Equal((Half)3.0f, rh.load());

        var bf = __float2bfloat16(2.0f);
        var rbf = new CudaAtomicRef<BFloat16>(ref bf);
        Assert.Equal(2.0f, __bfloat162float(rbf.fetch_add(__float2bfloat16(1.5f))));
        Assert.Equal(3.5f, __bfloat162float(rbf.fetch_sub(__float2bfloat16(0.5f))));
        Assert.Equal(3.0f, __bfloat162float(rbf.load()));
    }

    [Fact]
    public void CudaAtomicRefAddSubCoverRemainingNumericTypes()
    {
        var i = 10;
        var ri = new CudaAtomicRef<int>(ref i);
        Assert.Equal(10, ri.fetch_add(5));
        Assert.Equal(15, ri.fetch_sub(3));
        Assert.Equal(12, ri.load());

        var u = 2U;
        var ru = new CudaAtomicRef<uint>(ref u);
        Assert.Equal(2U, ru.fetch_add(3U));
        Assert.Equal(5U, ru.fetch_sub(7U));
        Assert.Equal(unchecked(5U - 7U), ru.load());

        var ul = 2UL;
        var rul = new CudaAtomicRef<ulong>(ref ul);
        Assert.Equal(2UL, rul.fetch_add(3UL));
        Assert.Equal(5UL, rul.fetch_sub(7UL));
        Assert.Equal(unchecked(5UL - 7UL), rul.load());

        var f = 1.5f;
        var rf = new CudaAtomicRef<float>(ref f);
        Same(1.5f, rf.fetch_add(2.0f));
        Same(3.5f, rf.fetch_sub(0.5f));
        Same(3.0f, rf.load());

        var d = 1.5;
        var rd = new CudaAtomicRef<double>(ref d);
        Same(1.5, rd.fetch_add(2.0));
        Same(3.5, rd.fetch_sub(0.5));
        Same(3.0, rd.load());
    }

    [Fact]
    public void CudaAtomicRefRejectsUnsupportedTypesAndScopes()
    {
        Assert.Throws<NotSupportedException>(() =>
        {
            var three = new int3 { x = 1, y = 2, z = 3 };
            _ = new CudaAtomicRef<int3>(ref three);
        });
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            var value = 1;
            _ = new CudaAtomicRef<int>(ref value, 99);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            byte value = 1;
            _ = new CudaAtomicRef<byte>(ref value).exchange(2);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            byte value = 1;
            byte exp = 1;
            _ = new CudaAtomicRef<byte>(ref value).compare_exchange_strong(ref exp, 2);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            var value = 1.0f;
            _ = new CudaAtomicRef<float>(ref value).fetch_and(2.0f);
        });
        Assert.Throws<NotSupportedException>(() =>
        {
            var value = UInt128.One;
            _ = new CudaAtomicRef<UInt128>(ref value).fetch_add(UInt128.One);
        });
    }
}
