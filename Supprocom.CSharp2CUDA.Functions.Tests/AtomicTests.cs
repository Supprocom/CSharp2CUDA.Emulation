using System.Globalization;
using System.Numerics;
using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// The Programming Guide's formula for each atomic on edge values, and each atomic with several threads on one
/// location, where the value at the end and the old values returned show that no update was lost.
/// </summary>
public sealed class AtomicTests
{
    private const int Threads = 4;
    private const int Rounds = 20000;
    private const int Operations = Threads * Rounds;

    private static readonly int[] Ints = [.. Inputs.Edges32.Select(x => (int)x)];
    private static readonly uint[] Uints = Inputs.Edges32;
    private static readonly ulong[] Ulongs = Inputs.Edges64;
    private static readonly long[] Longs = [.. Inputs.Edges64.Select(x => (long)x)];
    private static readonly ushort[] Ushorts = [0, 1, 2, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF];
    private static readonly float[] Floats = [.. Inputs.Edges32.Select(BitConverter.UInt32BitsToSingle)];

    private delegate T Atomic<T>(ref T address, T val);

    private delegate T CompareAndSwap<T>(ref T address, T compare, T val);

    [Fact]
    public void EachStoresItsFormulaAndReturnsTheOldValue()
    {
        Follows<int>(Ints, CudaCalls.atomicAdd, (old, val) => unchecked(old + val));
        Follows<uint>(Uints, CudaCalls.atomicAdd, (old, val) => unchecked(old + val));
        Follows<ulong>(Ulongs, CudaCalls.atomicAdd, (old, val) => unchecked(old + val));
        Follows<int>(Ints, CudaCalls.atomicSub, (old, val) => unchecked(old - val));
        Follows<uint>(Uints, CudaCalls.atomicSub, (old, val) => unchecked(old - val));
        Follows<int>(Ints, CudaCalls.atomicExch, (_, val) => val);
        Follows<uint>(Uints, CudaCalls.atomicExch, (_, val) => val);
        Follows<ulong>(Ulongs, CudaCalls.atomicExch, (_, val) => val);
        Follows<int>(Ints, CudaCalls.atomicMin, Math.Min);
        Follows<uint>(Uints, CudaCalls.atomicMin, Math.Min);
        Follows<ulong>(Ulongs, CudaCalls.atomicMin, Math.Min);
        Follows<long>(Longs, CudaCalls.atomicMin, Math.Min);
        Follows<int>(Ints, CudaCalls.atomicMax, Math.Max);
        Follows<uint>(Uints, CudaCalls.atomicMax, Math.Max);
        Follows<ulong>(Ulongs, CudaCalls.atomicMax, Math.Max);
        Follows<long>(Longs, CudaCalls.atomicMax, Math.Max);
        Follows<uint>(Uints, CudaCalls.atomicInc, (old, val) => old >= val ? 0 : old + 1);
        Follows<uint>(Uints, CudaCalls.atomicDec, (old, val) => old == 0 || old > val ? val : old - 1);
        Follows<int>(Ints, CudaCalls.atomicAnd, (old, val) => old & val);
        Follows<uint>(Uints, CudaCalls.atomicAnd, (old, val) => old & val);
        Follows<ulong>(Ulongs, CudaCalls.atomicAnd, (old, val) => old & val);
        Follows<int>(Ints, CudaCalls.atomicOr, (old, val) => old | val);
        Follows<uint>(Uints, CudaCalls.atomicOr, (old, val) => old | val);
        Follows<ulong>(Ulongs, CudaCalls.atomicOr, (old, val) => old | val);
        Follows<int>(Ints, CudaCalls.atomicXor, (old, val) => old ^ val);
        Follows<uint>(Uints, CudaCalls.atomicXor, (old, val) => old ^ val);
        Follows<ulong>(Ulongs, CudaCalls.atomicXor, (old, val) => old ^ val);
    }

    [Fact]
    public void BlockAndSystemFormsDoTheSame()
    {
        var all = typeof(CudaCalls).GetMethods()
            .Where(m => m.Name.StartsWith("atomic", StringComparison.Ordinal)
                && !string.Equals(m.Name, "atomic_thread_fence", StringComparison.Ordinal))
            .ToArray();
        var plain = all.Where(m => !m.Name.Contains('_', StringComparison.Ordinal)).ToArray();
        var nonGeneric = plain.Where(m => !m.IsGenericMethodDefinition).ToArray();
        var generic = plain.Where(m => m.IsGenericMethodDefinition).ToArray();
        Assert.Equal((3 * nonGeneric.Length) + (2 * generic.Length), all.Length);
        foreach (var method in nonGeneric)
        {
            var parameters = method.GetParameters().Select(p => p.ParameterType).ToArray();
            foreach (var suffix in (string[])["_block", "_system"])
            {
                var other = typeof(CudaCalls).GetMethod(method.Name + suffix, parameters)!;
                Assert.Equal(method.Name + suffix, other.GetCustomAttribute<CudaNameAttribute>()!.Name);
                AssertSameBehavior(method, other);
            }
        }

        foreach (var method in generic)
        {
            var paramCount = method.GetParameters().Length;
            Assert.DoesNotContain(
                all,
                m => string.Equals(m.Name, method.Name + "_system", StringComparison.Ordinal)
                    && m.IsGenericMethodDefinition
                    && m.GetParameters().Length == paramCount);
            var block = all.Single(
                m => string.Equals(m.Name, method.Name + "_block", StringComparison.Ordinal)
                    && m.IsGenericMethodDefinition
                    && m.GetParameters().Length == paramCount);
            Assert.Equal(method.Name + "_block", block.GetCustomAttribute<CudaNameAttribute>()!.Name);
            AssertSameBehavior(method.MakeGenericMethod(typeof(UInt128)), block.MakeGenericMethod(typeof(UInt128)));
        }
    }

    [Fact]
    public void FloatExchangeKeepsTheBits()
    {
        foreach (var old in Floats)
        {
            foreach (var val in Floats)
            {
                var location = old;
                var returned = CudaCalls.atomicExch(ref location, val);

                Assert.Equal(BitConverter.SingleToInt32Bits(old), BitConverter.SingleToInt32Bits(returned));
                Assert.Equal(BitConverter.SingleToInt32Bits(val), BitConverter.SingleToInt32Bits(location));
            }
        }
    }

    [Fact]
    public void CompareAndSwapStoresOnlyOnEquality()
    {
        Swaps<int>(Ints, CudaCalls.atomicCAS);
        Swaps<uint>(Uints, CudaCalls.atomicCAS);
        Swaps<ulong>(Ulongs, CudaCalls.atomicCAS);
        Swaps<ushort>(Ushorts, CudaCalls.atomicCAS);
    }

    [Fact]
    public void ThreadsLoseNoAdditionOrSubtraction()
    {
        var i = 0;
        AreTheValues(Together(_ => CudaCalls.atomicAdd(ref i, 1)), 0, 1);
        Assert.Equal(Operations, i);

        var u = 0U;
        AreTheValues(Together(_ => CudaCalls.atomicAdd(ref u, 1U)), 0, 1);
        Assert.Equal((uint)Operations, u);

        var l = 0UL;
        AreTheValues(Together(_ => CudaCalls.atomicAdd(ref l, 1UL << 32)), 0, 1UL << 32);
        Assert.Equal((ulong)Operations << 32, l);

        i = Operations;
        AreTheValues(Together(_ => CudaCalls.atomicSub(ref i, 1)), 1, 1);
        Assert.Equal(0, i);

        u = Operations;
        AreTheValues(Together(_ => CudaCalls.atomicSub(ref u, 1U)), 1, 1);
        Assert.Equal(0U, u);
    }

    [Fact]
    public void ThreadsLoseNoIncrementOrDecrement()
    {
        // Without reaching the limit, and then around it many times: every value comes back equally often.
        var u = 0U;
        AreTheValues(Together(_ => CudaCalls.atomicInc(ref u, uint.MaxValue)), 0, 1);
        Assert.Equal((uint)Operations, u);

        u = 0;
        var seen = Together(_ => CudaCalls.atomicInc(ref u, 9));
        Assert.All(seen.CountBy(x => x), count => Assert.Equal((count.Key < 10, Operations / 10), (true, count.Value)));

        u = 0;
        seen = Together(_ => CudaCalls.atomicDec(ref u, 9));
        Assert.All(seen.CountBy(x => x), count => Assert.Equal((count.Key < 10, Operations / 10), (true, count.Value)));
        Assert.Equal(0U, u);
    }

    [Fact]
    public void ThreadsAgreeOnTheSmallestAndLargest()
    {
        var (i, u, l, w) = (int.MaxValue, uint.MaxValue, long.MaxValue, ulong.MaxValue);
        Together(n =>
        {
            CudaCalls.atomicMin(ref i, -n);
            CudaCalls.atomicMin(ref u, (uint)(Operations - n));
            CudaCalls.atomicMin(ref l, -(long)n << 32);
            return CudaCalls.atomicMin(ref w, (ulong)(Operations - n) << 32);
        });
        Assert.Equal((1 - Operations, 1U, (long)(1 - Operations) << 32, 1UL << 32), (i, u, l, w));

        (i, u, l, w) = (int.MinValue, 0, long.MinValue, 0);
        Together(n =>
        {
            CudaCalls.atomicMax(ref i, n);
            CudaCalls.atomicMax(ref u, (uint)n);
            CudaCalls.atomicMax(ref l, (long)n << 32);
            return CudaCalls.atomicMax(ref w, (ulong)n << 32);
        });
        Assert.Equal(
            (Operations - 1, (uint)Operations - 1, (long)(Operations - 1) << 32, (ulong)(Operations - 1) << 32),
            (i, u, l, w));
    }

    [Fact]
    public void ThreadsLoseNoBit()
    {
        // Thread t works on bit t only, an odd number of times for XOR, so a lost update leaves its bit wrong.
        var (i, u, w) = (0, 0U, 0UL);
        Together(n =>
        {
            var bit = n / Rounds;
            CudaCalls.atomicXor(ref i, 1 << bit);
            CudaCalls.atomicXor(ref u, 1U << bit);
            return CudaCalls.atomicXor(ref w, 1UL << (bit + 32));
        });
        Assert.Equal((0, 0U, 0UL), (i, u, w));

        // Each operation sets (or clears) its own bit of a word once, and returns a word without (or with) it.
        for (var repeat = 0; repeat < 200; repeat++)
        {
            (i, u, w) = (0, 0U, 0UL);
            Together(
                n =>
                {
                    CudaCalls.atomicOr(ref i, 1 << n);
                    CudaCalls.atomicOr(ref u, 1U << n);
                    return CudaCalls.atomicOr(ref w, 1UL << (n + 32));
                },
                32);
            Assert.Equal((-1, uint.MaxValue, 0xFFFFFFFF00000000), (i, u, w));

            Together(
                n =>
                {
                    CudaCalls.atomicAnd(ref i, ~(1 << n));
                    CudaCalls.atomicAnd(ref u, ~(1U << n));
                    return CudaCalls.atomicAnd(ref w, ~(1UL << (n + 32)));
                },
                32);
            Assert.Equal((0, 0U, 0UL), (i, u, w));
        }
    }

    [Fact]
    public void ThreadsExchangeEveryValueOnce()
    {
        var (i, u, l, f) = (0, 0U, 0UL, 0f);
        var ints = new int[Operations];
        var uints = new uint[Operations];
        var longs = new ulong[Operations];
        var floats = new float[Operations];
        Together(n =>
        {
            ints[n] = CudaCalls.atomicExch(ref i, n + 1);
            uints[n] = CudaCalls.atomicExch(ref u, (uint)n + 1);
            longs[n] = CudaCalls.atomicExch(ref l, (ulong)n + 1);
            floats[n] = CudaCalls.atomicExch(ref f, n + 1);
            return n;
        });

        // What went in, plus the first value, is what came out plus what stayed.
        AreTheValues([.. ints, i], 0, 1);
        AreTheValues([.. uints, u], 0, 1);
        AreTheValues([.. longs, l], 0, 1);
        AreTheValues([.. floats, f], 0, 1);
    }

    [Fact]
    public void ThreadsBuildSumsFromCompareAndSwap()
    {
        var (i, u, l, s) = (0, 0U, 0UL, (ushort)0);
        Together(_ =>
        {
            int intSeen;
            do
            {
                intSeen = Volatile.Read(ref i);
            }
            while (CudaCalls.atomicCAS(ref i, intSeen, intSeen + 1) != intSeen);

            uint uintSeen;
            do
            {
                uintSeen = Volatile.Read(ref u);
            }
            while (CudaCalls.atomicCAS(ref u, uintSeen, uintSeen + 1) != uintSeen);

            ulong longSeen;
            do
            {
                longSeen = Volatile.Read(ref l);
            }
            while (CudaCalls.atomicCAS(ref l, longSeen, longSeen + 1) != longSeen);

            ushort shortSeen;
            do
            {
                shortSeen = Volatile.Read(ref s);
            }
            while (CudaCalls.atomicCAS(ref s, shortSeen, (ushort)(shortSeen + 1)) != shortSeen);

            return 0;
        });

        Assert.Equal((Operations, (uint)Operations, (ulong)Operations, unchecked((ushort)Operations)), (i, u, l, s));
    }

    private static void Follows<T>(T[] values, Atomic<T> atomic, Func<T, T, T> formula)
    {
        foreach (var old in values)
        {
            foreach (var val in values)
            {
                var location = old;
                var returned = atomic(ref location, val);

                Assert.Equal((old, formula(old, val)), (returned, location));
            }
        }
    }

    private static void Swaps<T>(T[] values, CompareAndSwap<T> atomic)
    {
        foreach (var old in values)
        {
            foreach (var compare in values)
            {
                foreach (var val in values)
                {
                    var location = old;
                    var returned = atomic(ref location, compare, val);

                    Assert.Equal((old, EqualityComparer<T>.Default.Equals(old, compare) ? val : old), (returned, location));
                }
            }
        }
    }

    private static void AssertSameBehavior(MethodInfo plain, MethodInfo scoped)
    {
        var parameters = plain.GetParameters().Select(p => p.ParameterType).ToArray();
        var type = parameters[0].GetElementType()!;
        int[] values = [0, 1, 2, 5, 100];
        foreach (var old in values)
        {
            foreach (var val in values)
            {
                object?[] expected = [.. parameters.Select((_, i) => AtomicSample(type, i == 0 ? old : val))];
                object?[] actual = [.. expected];

                // atomicCAS: compare against val, so that both outcomes occur.
                Assert.Equal(plain.Invoke(null, expected), scoped.Invoke(null, actual));
                Assert.Equal(expected[0], actual[0]);
            }
        }
    }

    private static object AtomicSample(Type type, int value)
    {
        if (type == typeof(Half))
        {
            return (Half)value;
        }

        if (type == typeof(Half2))
        {
            return new Half2 { x = (Half)value, y = (Half)(value + 1) };
        }

        if (type == typeof(BFloat16))
        {
            return CudaCalls.__float2bfloat16(value);
        }

        if (type == typeof(BFloat16x2))
        {
            return new BFloat16x2 { x = CudaCalls.__float2bfloat16(value), y = CudaCalls.__float2bfloat16(value + 1) };
        }

        if (type == typeof(UInt128))
        {
            return (UInt128)value;
        }

        return Convert.ChangeType(value, type, CultureInfo.InvariantCulture);
    }

    private static void AreTheValues<T>(T[] seen, ulong first, ulong step)
        where T : INumber<T>
    {
        Array.Sort(seen);
        for (var n = 0; n < seen.Length; n++)
        {
            Assert.Equal(T.CreateTruncating(first + ((ulong)n * step)), seen[n]);
        }
    }

    // Runs operation 0 to count - 1, a quarter on each thread, all four starting together.
    private static T[] Together<T>(Func<int, T> operation, int count = Operations)
    {
        var results = new T[count];
        using var start = new Barrier(Threads);
        var threads = Enumerable.Range(0, Threads).Select(t => new Thread(() =>
        {
            start.SignalAndWait();
            for (var n = t * (count / Threads); n < (t + 1) * (count / Threads); n++)
            {
                results[n] = operation(n);
            }
        })).ToArray();
        foreach (var thread in threads)
        {
            thread.Start();
        }

        foreach (var thread in threads)
        {
            thread.Join();
        }

        return results;
    }
}
