using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Converts each element of <paramref name="source"/> to <typeparamref name="TDst"/> using default ties-to-even rounding without saturation.</summary>
    /// <remarks>
    /// <para>Result: single rounding without intermediate float double rounding.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::element_cast</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::element_cast")]
    public static tile<TDst, S> element_cast<TDst, TSrc, S>(in tile<TSrc, S> source)
        where S : struct, IShape =>
        element_cast<TDst, TSrc, S>(source, rounding_mode.round_ties_to_even, saturation_mode.saturate_none);

    /// <summary>Converts each element of <paramref name="source"/> to <typeparamref name="TDst"/> with explicit rounding and saturation modes.</summary>
    /// <remarks>
    /// <para>
    /// Result: single rounding for binary floats (supports all rounding modes; small-float formats map ties-to-away,
    /// approximate, and full to nearest-even via <c>SmallFloatEncoding</c>). Integer targets clamp out-of-range values
    /// and yield 0 for NaN.
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::element_cast</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::element_cast")]
    public static tile<TDst, S> element_cast<TDst, TSrc, S>(
        in tile<TSrc, S> source,
        rounding_mode rounding,
        saturation_mode saturation = saturation_mode.saturate_none)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new TDst[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileCast.Convert<TSrc, TDst>(source[i], rounding, saturation);
        }

        return new tile<TDst, S>(result);
    }

    /// <summary>Reinterprets the raw bits of each element of <paramref name="source"/> as <typeparamref name="TDst"/>.</summary>
    /// <remarks>
    /// <para>Result: exact bit-for-bit reinterpretation (throws <see cref="ArgumentException"/> if element byte sizes differ).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::element_bitcast</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::element_bitcast")]
    public static tile<TDst, S> element_bitcast<TDst, TSrc, S>(in tile<TSrc, S> source)
        where S : struct, IShape
    {
        if (Unsafe.SizeOf<TSrc>() != Unsafe.SizeOf<TDst>())
        {
            throw new ArgumentException("element_bitcast requires source and destination element types of equal byte size.", nameof(source));
        }

        var count = TileShape.Count<S>();
        var result = new TDst[count];
        for (var i = 0; i < count; i++)
        {
            var value = source[i];
            result[i] = Unsafe.As<TSrc, TDst>(ref value);
        }

        return new tile<TDst, S>(result);
    }
}
