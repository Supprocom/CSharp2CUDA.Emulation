namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Pass-through alignment hint returning <paramref name="address"/> unchanged without performing a runtime check.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through (CUDA leaves misalignment undefined; managed arrays promise no 16-byte alignment).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_aligned</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_aligned")]
    public static ptr<T> assume_aligned<T>(ptr<T> address, int bytes)
        where T : unmanaged
    {
        _ = bytes;
        return address;
    }

    /// <summary>Pass-through alignment hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_aligned</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_aligned")]
    public static tile<T, S> assume_aligned<T, S>(in tile<T, S> value, int bytes)
        where T : struct
        where S : struct, IShape
    {
        _ = bytes;
        return value;
    }

    /// <summary>Pass-through strided alignment hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_aligned_strided</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_aligned_strided")]
    public static T assume_aligned_strided<T>(T value, int bytes, int stride)
    {
        _ = bytes;
        _ = stride;
        return value;
    }

    /// <summary>Pass-through blocked-layout hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_blocked</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_blocked")]
    public static tile<T, S> assume_blocked<T, S>(in tile<T, S> value, params int[] blockSizes)
        where T : struct
        where S : struct, IShape
    {
        _ = blockSizes;
        return value;
    }

    /// <summary>Pass-through range hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_bounded</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_bounded")]
    public static T assume_bounded<T>(T value, T lower, T upper)
    {
        _ = lower;
        _ = upper;
        return value;
    }

    /// <summary>Pass-through upper-bound hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_bounded_above</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_bounded_above")]
    public static T assume_bounded_above<T>(T value, T upper)
    {
        _ = upper;
        return value;
    }

    /// <summary>Pass-through lower-bound hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_bounded_below</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_bounded_below")]
    public static T assume_bounded_below<T>(T value, T lower)
    {
        _ = lower;
        return value;
    }

    /// <summary>Pass-through divisibility hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_divisible</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_divisible")]
    public static T assume_divisible<T>(T value, int divisor)
    {
        _ = divisor;
        return value;
    }

    /// <summary>Pass-through strided divisibility hint returning <paramref name="value"/> unchanged.</summary>
    /// <remarks>
    /// <para>Result: exact pass-through.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::assume_divisible_strided</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::assume_divisible_strided")]
    public static T assume_divisible_strided<T>(T value, int divisor, int stride)
    {
        _ = divisor;
        _ = stride;
        return value;
    }
}
