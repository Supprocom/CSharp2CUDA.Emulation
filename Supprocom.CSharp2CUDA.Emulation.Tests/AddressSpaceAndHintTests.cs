using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.CudaCalls;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

public sealed class AddressSpaceAndHintTests
{
    [Fact]
    public unsafe void IsSharedReturnsOneForSharedMemoryAndZeroForHeapAndStack()
    {
        var heap = new int[4];
        var sharedResults = new ConcurrentBag<uint>();
        var otherResults = new ConcurrentBag<uint>();

        launch(2, 2, 16, () =>
        {
            var array = sharedArray<int>("array", 4);
            var bytes = sharedDynamic<byte>();
            ref var single = ref shared<int>("single");
            var local = 0;

            fixed (int* arrayPtr = array)
            fixed (int* heapPtr = heap)
            fixed (byte* bytesPtr = bytes)
            {
                sharedResults.Add(__isShared(ref single));
                sharedResults.Add(__isShared(Unsafe.AsPointer(ref single)));
                sharedResults.Add(__isShared(ref array[0]));
                sharedResults.Add(__isShared(arrayPtr));
                sharedResults.Add(__isShared(ref array[3]));
                sharedResults.Add(__isShared(arrayPtr + 3));
                sharedResults.Add(__isShared(ref bytes[0]));
                sharedResults.Add(__isShared(bytesPtr));
                sharedResults.Add(__isShared(ref bytes[15]));
                sharedResults.Add(__isShared(bytesPtr + 15));
                otherResults.Add(__isShared(ref heap[0]));
                otherResults.Add(__isShared(heapPtr));
                otherResults.Add(__isShared(ref local));
                otherResults.Add(__isShared(&local));
                otherResults.Add(__isShared(ref Unsafe.Add(ref bytes[0], 16)));
                otherResults.Add(__isShared(bytesPtr + 16));
            }
        });

        Assert.Equal(40, sharedResults.Count);
        Assert.All(sharedResults, result => Assert.Equal(1U, result));
        Assert.Equal(24, otherResults.Count);
        Assert.All(otherResults, result => Assert.Equal(0U, result));
    }

    [Fact]
    public unsafe void IsSharedReturnsZeroOutsideLaunch()
    {
        var heap = new int[4];
        var local = 0;

        fixed (int* heapPtr = heap)
        {
            Assert.Equal(0U, __isShared(ref heap[0]));
            Assert.Equal(0U, __isShared(heapPtr));
        }

        Assert.Equal(0U, __isShared(ref local));
        Assert.Equal(0U, __isShared(&local));
    }

    [Fact]
    public unsafe void IsGlobalReturnsZeroForSharedMemoryAndOneOtherwise()
    {
        var heap = new int[4];
        var sharedResults = new ConcurrentBag<uint>();
        var otherResults = new ConcurrentBag<uint>();

        launch(2, 2, 16, () =>
        {
            var array = sharedArray<int>("array", 4);
            var bytes = sharedDynamic<byte>();
            ref var single = ref shared<int>("single");
            var local = 0;

            fixed (int* arrayPtr = array)
            fixed (int* heapPtr = heap)
            fixed (byte* bytesPtr = bytes)
            {
                sharedResults.Add(__isGlobal(ref single));
                sharedResults.Add(__isGlobal(Unsafe.AsPointer(ref single)));
                sharedResults.Add(__isGlobal(ref array[0]));
                sharedResults.Add(__isGlobal(arrayPtr));
                sharedResults.Add(__isGlobal(ref bytes[0]));
                sharedResults.Add(__isGlobal(bytesPtr));
                otherResults.Add(__isGlobal(ref heap[0]));
                otherResults.Add(__isGlobal(heapPtr));
                otherResults.Add(__isGlobal(ref local));
                otherResults.Add(__isGlobal(&local));
                otherResults.Add(__isGlobal(ref Unsafe.Add(ref bytes[0], 16)));
                otherResults.Add(__isGlobal(bytesPtr + 16));
            }
        });

        Assert.Equal(24, sharedResults.Count);
        Assert.All(sharedResults, result => Assert.Equal(0U, result));
        Assert.Equal(24, otherResults.Count);
        Assert.All(otherResults, result => Assert.Equal(1U, result));
    }

    [Fact]
    public unsafe void ConstantGridConstantAndLocalPredicatesReturnZero()
    {
        var heap = new int[4];
        var results = new ConcurrentBag<uint>();

        launch(1, 2, 16, () =>
        {
            ref var single = ref shared<int>("single");
            var local = 0;
            fixed (int* heapPtr = heap)
            {
                RecordZeroPredicates(ref single, Unsafe.AsPointer(ref single), results);
                RecordZeroPredicates(ref heap[0], heapPtr, results);
                RecordZeroPredicates(ref local, &local, results);
            }
        });

        var outsideLocal = 0;
        fixed (int* heapPtr = heap)
        {
            RecordZeroPredicates(ref heap[0], heapPtr, results);
            RecordZeroPredicates(ref outsideLocal, &outsideLocal, results);
        }

        Assert.Equal(48, results.Count);
        Assert.All(results, result => Assert.Equal(0U, result));
    }

    [Fact]
    public unsafe void AddressSpaceConversionsRoundTripPinnedHeapAndSharedPointers()
    {
        var heap = new int[4];
        fixed (int* heapPtr = heap)
        {
            AssertConversionsRoundTrip(heapPtr);
        }

        launch(1, 2, 16, () =>
        {
            var array = sharedArray<int>("array", 4);
            var bytes = sharedDynamic<byte>();
            ref var single = ref shared<int>("single");

            fixed (int* arrayPtr = array)
            fixed (byte* bytesPtr = bytes)
            {
                AssertConversionsRoundTrip(Unsafe.AsPointer(ref single));
                AssertConversionsRoundTrip(arrayPtr);
                AssertConversionsRoundTrip(bytesPtr);
            }
        });
    }

    [Theory]
    [InlineData(5)]
    public void AssumeAndExpectHintsPreserveSemantics(int positive)
    {
        __builtin_assume(positive > 0);
        __assume(positive > 0);

        Assert.Equal(new CLong(-12345), __builtin_expect(new CLong(-12345), new CLong(0)));
        Assert.Equal(new CLong(42), __builtin_expect(new CLong(42), new CLong(42)));
        Assert.Equal(new CLong(int.MinValue), __builtin_expect(new CLong(int.MinValue), new CLong(int.MaxValue)));
    }

    [Fact]
    public void UnreachableThrowsUnreachableException() =>
        Assert.Throws<UnreachableException>(() => __builtin_unreachable());

    [Theory]
    [InlineData(0)]
    [InlineData(42)]
    public void BuiltinConstantPReturnsZero(int runtimeValue)
    {
        Assert.Equal(0, __builtin_constant_p(42));
        Assert.Equal(0, __builtin_constant_p(runtimeValue));
        Assert.Equal(0, __builtin_constant_p("constant"));
    }

    [Fact]
    public unsafe void BuiltinAssumeAlignedReturnsExactReferenceAndPointer()
    {
        var value = 12;
        ref var alignedRef = ref __builtin_assume_aligned(ref value, 32);
        ref var offsetRef = ref __builtin_assume_aligned(ref value, 32, 8);
        Assert.True(Unsafe.AreSame(ref value, ref alignedRef));
        Assert.True(Unsafe.AreSame(ref value, ref offsetRef));

        offsetRef = 42;
        Assert.Equal(42, value);

        var heap = new int[4];
        fixed (int* heapPtr = heap)
        {
            Assert.Equal((nuint)heapPtr, (nuint)__builtin_assume_aligned(heapPtr, 32));
            Assert.Equal((nuint)heapPtr, (nuint)__builtin_assume_aligned(heapPtr, 32, 8));
        }

        var localPtr = &value;
        Assert.Equal((nuint)localPtr, (nuint)__builtin_assume_aligned(localPtr, 16));
        Assert.Equal((nuint)localPtr, (nuint)__builtin_assume_aligned(localPtr, 16, -4));
    }

    private static unsafe void RecordZeroPredicates<T>(ref T location, void* pointer, ConcurrentBag<uint> results)
        where T : unmanaged
    {
        results.Add(__isConstant(ref location));
        results.Add(__isConstant(pointer));
        results.Add(__isGridConstant(ref location));
        results.Add(__isGridConstant(pointer));
        results.Add(__isLocal(ref location));
        results.Add(__isLocal(pointer));
    }

    private static unsafe void AssertConversionsRoundTrip(void* ptr)
    {
        var expected = (nuint)ptr;

        var global = __cvta_generic_to_global(ptr);
        var sharedAddress = __cvta_generic_to_shared(ptr);
        var constant = __cvta_generic_to_constant(ptr);
        var local = __cvta_generic_to_local(ptr);

        Assert.Equal(expected, global);
        Assert.Equal(expected, sharedAddress);
        Assert.Equal(expected, constant);
        Assert.Equal(expected, local);

        Assert.Equal(expected, (nuint)__cvta_global_to_generic(global));
        Assert.Equal(expected, (nuint)__cvta_shared_to_generic(sharedAddress));
        Assert.Equal(expected, (nuint)__cvta_constant_to_generic(constant));
        Assert.Equal(expected, (nuint)__cvta_local_to_generic(local));
    }
}
