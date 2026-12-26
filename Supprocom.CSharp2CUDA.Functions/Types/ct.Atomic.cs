namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_add</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_add")]
    public static int atomic_add(ptr<int> target, int value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static uint atomic_add(ptr<uint> target, uint value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static ulong atomic_add(ptr<ulong> target, ulong value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static float atomic_add(ptr<float> target, float value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static double atomic_add(ptr<double> target, double value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static Half atomic_add(ptr<Half> target, Half value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static Half2 atomic_add(ptr<Half2> target, Half2 value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static BFloat16 atomic_add(ptr<BFloat16> target, BFloat16 value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static BFloat16x2 atomic_add(ptr<BFloat16x2> target, BFloat16x2 value) => CudaCalls.atomicAdd(ref target.ElementRef(), value);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<int, S> atomic_add<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<uint, S> atomic_add<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<ulong, S> atomic_add<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<float, S> atomic_add<S>(in tile<ptr<float>, S> addresses, in tile<float, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<double, S> atomic_add<S>(in tile<ptr<double>, S> addresses, in tile<double, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<Half, S> atomic_add<S>(in tile<ptr<Half>, S> addresses, in tile<Half, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<Half2, S> atomic_add<S>(in tile<ptr<Half2>, S> addresses, in tile<Half2, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<BFloat16, S> atomic_add<S>(in tile<ptr<BFloat16>, S> addresses, in tile<BFloat16, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically adds each lane of <paramref name="values"/> to <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_add")]
    public static tile<BFloat16x2, S> atomic_add<S>(in tile<ptr<BFloat16x2>, S> addresses, in tile<BFloat16x2, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_add);

    /// <summary>Atomically subtracts <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_sub</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_sub")]
    public static int atomic_sub(ptr<int> target, int value) => CudaCalls.atomicSub(ref target.ElementRef(), value);

    /// <summary>Atomically subtracts <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_sub")]
    public static uint atomic_sub(ptr<uint> target, uint value) => CudaCalls.atomicSub(ref target.ElementRef(), value);

    /// <summary>Atomically subtracts each lane of <paramref name="values"/> from <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_sub")]
    public static tile<int, S> atomic_sub<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_sub);

    /// <summary>Atomically subtracts each lane of <paramref name="values"/> from <paramref name="addresses"/> and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_sub")]
    public static tile<uint, S> atomic_sub<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_sub);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_and</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_and")]
    public static int atomic_and(ptr<int> target, int value) => CudaCalls.atomicAnd(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_and")]
    public static uint atomic_and(ptr<uint> target, uint value) => CudaCalls.atomicAnd(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise AND with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_and")]
    public static ulong atomic_and(ptr<ulong> target, ulong value) => CudaCalls.atomicAnd(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise AND per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_and")]
    public static tile<int, S> atomic_and<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_and);

    /// <summary>Atomically applies bitwise AND per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_and")]
    public static tile<uint, S> atomic_and<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_and);

    /// <summary>Atomically applies bitwise AND per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_and")]
    public static tile<ulong, S> atomic_and<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_and);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_or</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_or")]
    public static int atomic_or(ptr<int> target, int value) => CudaCalls.atomicOr(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_or")]
    public static uint atomic_or(ptr<uint> target, uint value) => CudaCalls.atomicOr(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise OR with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_or")]
    public static ulong atomic_or(ptr<ulong> target, ulong value) => CudaCalls.atomicOr(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise OR per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_or")]
    public static tile<int, S> atomic_or<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_or);

    /// <summary>Atomically applies bitwise OR per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_or")]
    public static tile<uint, S> atomic_or<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_or);

    /// <summary>Atomically applies bitwise OR per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_or")]
    public static tile<ulong, S> atomic_or<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_or);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_xor</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xor")]
    public static int atomic_xor(ptr<int> target, int value) => CudaCalls.atomicXor(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_xor")]
    public static uint atomic_xor(ptr<uint> target, uint value) => CudaCalls.atomicXor(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise XOR with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_xor")]
    public static ulong atomic_xor(ptr<ulong> target, ulong value) => CudaCalls.atomicXor(ref target.ElementRef(), value);

    /// <summary>Atomically applies bitwise XOR per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xor")]
    public static tile<int, S> atomic_xor<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xor);

    /// <summary>Atomically applies bitwise XOR per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xor")]
    public static tile<uint, S> atomic_xor<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xor);

    /// <summary>Atomically applies bitwise XOR per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xor")]
    public static tile<ulong, S> atomic_xor<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xor);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_max</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_max")]
    public static int atomic_max(ptr<int> target, int value) => CudaCalls.atomicMax(ref target.ElementRef(), value);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static uint atomic_max(ptr<uint> target, uint value) => CudaCalls.atomicMax(ref target.ElementRef(), value);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static ulong atomic_max(ptr<ulong> target, ulong value) => CudaCalls.atomicMax(ref target.ElementRef(), value);

    /// <summary>Atomically stores the maximum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static long atomic_max(ptr<long> target, long value) => CudaCalls.atomicMax(ref target.ElementRef(), value);

    /// <summary>Atomically stores the maximum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static tile<int, S> atomic_max<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_max);

    /// <summary>Atomically stores the maximum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static tile<uint, S> atomic_max<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_max);

    /// <summary>Atomically stores the maximum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static tile<ulong, S> atomic_max<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_max);

    /// <summary>Atomically stores the maximum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_max")]
    public static tile<long, S> atomic_max<S>(in tile<ptr<long>, S> addresses, in tile<long, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_max);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_min</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_min")]
    public static int atomic_min(ptr<int> target, int value) => CudaCalls.atomicMin(ref target.ElementRef(), value);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static uint atomic_min(ptr<uint> target, uint value) => CudaCalls.atomicMin(ref target.ElementRef(), value);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static ulong atomic_min(ptr<ulong> target, ulong value) => CudaCalls.atomicMin(ref target.ElementRef(), value);

    /// <summary>Atomically stores the minimum with <paramref name="value"/> at <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static long atomic_min(ptr<long> target, long value) => CudaCalls.atomicMin(ref target.ElementRef(), value);

    /// <summary>Atomically stores the minimum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static tile<int, S> atomic_min<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_min);

    /// <summary>Atomically stores the minimum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static tile<uint, S> atomic_min<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_min);

    /// <summary>Atomically stores the minimum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static tile<ulong, S> atomic_min<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_min);

    /// <summary>Atomically stores the minimum per lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_min")]
    public static tile<long, S> atomic_min<S>(in tile<ptr<long>, S> addresses, in tile<long, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_min);

    /// <summary>Atomically exchanges <paramref name="value"/> into <paramref name="target"/> and returns the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_xchg</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static int atomic_xchg(ptr<int> target, int value) => CudaCalls.atomicExch(ref target.ElementRef(), value);

    /// <summary>Atomically exchanges <paramref name="value"/> into <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static uint atomic_xchg(ptr<uint> target, uint value) => CudaCalls.atomicExch(ref target.ElementRef(), value);

    /// <summary>Atomically exchanges <paramref name="value"/> into <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static ulong atomic_xchg(ptr<ulong> target, ulong value) => CudaCalls.atomicExch(ref target.ElementRef(), value);

    /// <summary>Atomically exchanges <paramref name="value"/> into <paramref name="target"/> and returns the previous value.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static float atomic_xchg(ptr<float> target, float value) => CudaCalls.atomicExch(ref target.ElementRef(), value);

    /// <summary>Atomically exchanges each lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static tile<int, S> atomic_xchg<S>(in tile<ptr<int>, S> addresses, in tile<int, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xchg);

    /// <summary>Atomically exchanges each lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static tile<uint, S> atomic_xchg<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xchg);

    /// <summary>Atomically exchanges each lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static tile<ulong, S> atomic_xchg<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xchg);

    /// <summary>Atomically exchanges each lane and returns the previous values.</summary>
    [CudaName("cuda::tiles::atomic_xchg")]
    public static tile<float, S> atomic_xchg<S>(in tile<ptr<float>, S> addresses, in tile<float, S> values)
        where S : struct, IShape => MapAtomic(addresses, values, atomic_xchg);

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, returning the previous value.</summary>
    /// <remarks><para>Result: exact.</para><para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atomic_compare_exchange</c>.</para></remarks>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static int atomic_compare_exchange(ptr<int> target, int expected, int desired) =>
        CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, writing the read value back to <paramref name="expected"/> on failure too.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static int atomic_compare_exchange(ptr<int> target, ref int expected, int desired)
    {
        var read = CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);
        expected = read;
        return read;
    }

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, returning the previous value.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static uint atomic_compare_exchange(ptr<uint> target, uint expected, uint desired) =>
        CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, writing the read value back to <paramref name="expected"/> on failure too.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static uint atomic_compare_exchange(ptr<uint> target, ref uint expected, uint desired)
    {
        var read = CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);
        expected = read;
        return read;
    }

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, returning the previous value.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static ulong atomic_compare_exchange(ptr<ulong> target, ulong expected, ulong desired) =>
        CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, writing the read value back to <paramref name="expected"/> on failure too.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static ulong atomic_compare_exchange(ptr<ulong> target, ref ulong expected, ulong desired)
    {
        var read = CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);
        expected = read;
        return read;
    }

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, returning the previous value.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static ushort atomic_compare_exchange(ptr<ushort> target, ushort expected, ushort desired) =>
        CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);

    /// <summary>Atomically replaces <paramref name="target"/> with <paramref name="desired"/> if equal to <paramref name="expected"/>, writing the read value back to <paramref name="expected"/> on failure too.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static ushort atomic_compare_exchange(ptr<ushort> target, ref ushort expected, ushort desired)
    {
        var read = CudaCalls.atomicCAS(ref target.ElementRef(), expected, desired);
        expected = read;
        return read;
    }

    /// <summary>Atomically compares and exchanges each lane, returning the previous values.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<int, S> atomic_compare_exchange<S>(in tile<ptr<int>, S> addresses, in tile<int, S> expected, in tile<int, S> desired)
        where S : struct, IShape => MapCas(addresses, expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, writing read values back into <paramref name="expected"/> (including on failure).</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<int, S> atomic_compare_exchange<S>(in tile<ptr<int>, S> addresses, ref tile<int, S> expected, in tile<int, S> desired)
        where S : struct, IShape => MapCasRef(addresses, ref expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, returning the previous values.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<uint, S> atomic_compare_exchange<S>(in tile<ptr<uint>, S> addresses, in tile<uint, S> expected, in tile<uint, S> desired)
        where S : struct, IShape => MapCas(addresses, expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, writing read values back into <paramref name="expected"/> (including on failure).</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<uint, S> atomic_compare_exchange<S>(in tile<ptr<uint>, S> addresses, ref tile<uint, S> expected, in tile<uint, S> desired)
        where S : struct, IShape => MapCasRef(addresses, ref expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, returning the previous values.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<ulong, S> atomic_compare_exchange<S>(in tile<ptr<ulong>, S> addresses, in tile<ulong, S> expected, in tile<ulong, S> desired)
        where S : struct, IShape => MapCas(addresses, expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, writing read values back into <paramref name="expected"/> (including on failure).</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<ulong, S> atomic_compare_exchange<S>(in tile<ptr<ulong>, S> addresses, ref tile<ulong, S> expected, in tile<ulong, S> desired)
        where S : struct, IShape => MapCasRef(addresses, ref expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, returning the previous values.</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<ushort, S> atomic_compare_exchange<S>(in tile<ptr<ushort>, S> addresses, in tile<ushort, S> expected, in tile<ushort, S> desired)
        where S : struct, IShape => MapCas(addresses, expected, desired, atomic_compare_exchange);

    /// <summary>Atomically compares and exchanges each lane, writing read values back into <paramref name="expected"/> (including on failure).</summary>
    [CudaName("cuda::tiles::atomic_compare_exchange")]
    public static tile<ushort, S> atomic_compare_exchange<S>(in tile<ptr<ushort>, S> addresses, ref tile<ushort, S> expected, in tile<ushort, S> desired)
        where S : struct, IShape => MapCasRef(addresses, ref expected, desired, atomic_compare_exchange);

    private static tile<T, S> MapAtomic<T, S>(in tile<ptr<T>, S> addresses, in tile<T, S> values, Func<ptr<T>, T, T> op)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(addresses[i], values[i]);
        }

        return new tile<T, S>(result);
    }

    private static tile<T, S> MapCas<T, S>(
        in tile<ptr<T>, S> addresses,
        in tile<T, S> expected,
        in tile<T, S> desired,
        Func<ptr<T>, T, T, T> op)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(addresses[i], expected[i], desired[i]);
        }

        return new tile<T, S>(result);
    }

    private static tile<T, S> MapCasRef<T, S>(
        in tile<ptr<T>, S> addresses,
        ref tile<T, S> expected,
        in tile<T, S> desired,
        Func<ptr<T>, T, T, T> op)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(addresses[i], expected[i], desired[i]);
        }

        expected = new tile<T, S>((T[])result.Clone());
        return new tile<T, S>(result);
    }
}
