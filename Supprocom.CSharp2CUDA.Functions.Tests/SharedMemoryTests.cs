using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed unsafe class SharedMemoryTests
{
    private static int _global;

    [Fact]
    public void ANameInAMethodIsOneVariableForTheBlock()
    {
        var addresses = new ConcurrentBag<(nint A, nint B, nint Other, nint Single)>();

        launch(3, 64, () =>
        {
            fixed (int* a = sharedArray<int>("a", 10), b = sharedArray<int>("b", 10))
            {
                var other = Other();
                addresses.Add(((nint)a, (nint)b, other, (nint)Unsafe.AsPointer(ref shared<int>("n"))));
            }
        });

        var one = addresses.First();
        Assert.All(addresses, other => Assert.Equal(one, other));
        Assert.Equal(4, new[] { one.A, one.B, one.Other, one.Single }.Distinct().Count());
    }

    private static nint Other()
    {
        fixed (int* a = sharedArray<int>("a", 10))
        {
            return (nint)a;
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void AnotherTypeOrLengthForTheSameVariableThrows(int which)
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 1, () =>
        {
            sharedArray<int>("v", 4);
            if (which == 0)
            {
                sharedArray<uint>("v", 4);
            }
            else
            {
                sharedArray<int>("v", 5);
            }
        }));

        Assert.Contains("'v'", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryBlockStartsWithZeros()
    {
        var dirty = 0;

        launch(4, 32, 64, () =>
        {
            var array = sharedArray<long>("array", 32);
            var bytes = sharedDynamic<byte>();
            ref var one = ref shared<double>("one");
            if (one != 0 || array[(int)threadIdx.x] != 0 || bytes[(int)threadIdx.x] != 0)
            {
                Interlocked.Increment(ref dirty);
            }

            __syncthreads();
            array[(int)threadIdx.x] = -1;
            bytes[(int)threadIdx.x] = 1;
            one = 1;
        });

        Assert.Equal(0, dirty);
    }

    [Fact]
    public void EveryArrayStartsAtAMultipleOfItsTypesAlignment()
    {
        var wrong = 0;

        launch(1, 1, 160, () =>
        {
            // Many arrays of several lengths: a new managed array starts at 8 more than a multiple of 16 as often
            // as at one.
            for (var i = 0; i < 64; i++)
            {
                fixed (float4* four = sharedArray<float4>($"four{i}", 1 + (i % 5)))
                fixed (int2* two = sharedArray<int2>($"two{i}", 1 + (i % 3)))
                {
                    wrong += (nint)four % 16 == 0 && (nint)two % 8 == 0 ? 0 : 1;
                }
            }

            fixed (double2* dynamic = sharedDynamic<double2>())
            {
                wrong += (nint)dynamic % 16 == 0 ? 0 : 1;
            }
        });

        Assert.Equal(0, wrong);
    }

    [Fact]
    public void AddressesStayWhereTheyAre()
    {
        var moved = 0;

        launch(8, 4, () =>
        {
            ref var first = ref shared<int>("first");
            var before = (nint)Unsafe.AsPointer(ref first);
            for (var i = 0; i < 40; i++)
            {
                sharedArray<byte>($"more{i}", 1000);
            }

            GC.Collect();
            if (before != (nint)Unsafe.AsPointer(ref shared<int>("first")))
            {
                Interlocked.Increment(ref moved);
            }
        });

        Assert.Equal(0, moved);
    }

    [Fact]
    public void DynamicMemoryIsAsManyElementsAsFitInTheBytesGiven()
    {
        var lengths = new ConcurrentBag<(int, int)>();
        var sum = 0;

        launch(2, 8, 4 * 9, () =>
        {
            var ints = sharedDynamic<int>();
            ints[(int)threadIdx.x] = 1;
            __syncthreads();
            if (threadIdx.x == 0)
            {
                Interlocked.Add(ref sum, MemoryMarshal.Cast<int, byte>(sharedDynamic<int>()).Count((byte)1));
            }

            lengths.Add((ints.Length, sharedDynamic<int>().Length));
        });
        launch(1, 1, 23, () => lengths.Add((sharedDynamic<double>().Length, sharedDynamic<double>().Length)));
        launch(1, 1, () => lengths.Add((sharedDynamic<int>().Length, 0)));

        Assert.Equal(16, sum);
        Assert.Equal([(0, 0), (2, 2), .. Enumerable.Repeat((9, 9), 16)], lengths.Order());
    }

    [Fact]
    public void ZeroLengthAlignedSharedAllocationsReturnEmptySpans()
    {
        var lengths = new List<int>();

        launch(1, 1, 0, () => lengths.Add(sharedDynamic<float4>().Length));
        launch(1, 1, 8, () => lengths.Add(sharedDynamic<float4>().Length));
        launch(1, 1, () => lengths.Add(sharedArray<float4>("empty", 0).Length));

        Assert.Equal([0, 0, 0], lengths);
    }

    [Fact]
    public void DynamicMemoryHasOneTypeInABlock()
    {
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 1, 16, () =>
        {
            sharedDynamic<int>();
            sharedDynamic<uint>();
        }));

        Assert.Contains("MemoryMarshal.Cast", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ANextBlockMayUseTheDynamicMemoryAsAnotherType() =>
        launch(2, 4, 16, () =>
        {
            if (blockIdx.x == 0)
            {
                sharedDynamic<int>()[0] = 1;
            }
            else
            {
                sharedDynamic<float>()[0] = 1;
            }
        });

    [Fact]
    public void SharedMemoryKnowsItsLocations()
    {
        var managed = new int[4];
        var inside = new ConcurrentBag<bool>();
        var outside = new ConcurrentBag<bool>();

        launch(2, 2, 12, () =>
        {
            var array = sharedArray<float4>("array", 3);
            var bytes = sharedDynamic<byte>();
            var local = 0;
            _global = 1;
            inside.Add(SharedMemory.Contains(ref array[0]));
            inside.Add(SharedMemory.Contains(ref array[2].w));
            inside.Add(SharedMemory.Contains(ref bytes[0]));
            inside.Add(SharedMemory.Contains(ref bytes[11]));
            inside.Add(SharedMemory.Contains(ref shared<int>("n")));
            outside.Add(SharedMemory.Contains(ref managed[0]));
            outside.Add(SharedMemory.Contains(ref local));
            outside.Add(SharedMemory.Contains(ref _global));
            outside.Add(SharedMemory.Contains(ref Unsafe.Add(ref bytes[0], 12)));
        });
        outside.Add(SharedMemory.Contains(ref managed[0]));

        Assert.Equal(Enumerable.Repeat(true, 20), inside);
        Assert.Equal(Enumerable.Repeat(false, 17), outside);
    }
}
