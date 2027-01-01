using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Converts each element of <paramref name="source"/> to <typeparamref name="TDst"/> by the tile "scalar conversion".</summary>
    /// <remarks>
    /// <para>
    /// Result: exact. Floating point to integer rounds toward zero (out of range takes the nearest integer and NaN takes 0,
    /// where CUDA leaves it undefined); integer to integer is the C++ conversion (modulo the width); to <see cref="bool"/>
    /// nonzero is true. To <see cref="Fp8E8M0"/> rounds toward positive, to every other floating-point type ties to even.
    /// A number outside the range of an 8-, 6- or 4-bit format takes its nearest finite value, and NaN to
    /// <see cref="Fp4E2M1"/> takes its greatest positive value.
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, "scalar conversion" and <c>cuda::tiles::element_cast</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::element_cast")]
    public static tile<TDst, S> element_cast<TDst, TSrc, S>(in tile<TSrc, S> source)
        where TDst : struct
        where TSrc : struct
        where S : struct, IShape =>
        CastElements<TDst, TSrc, S>(source, rounding: null);

    /// <summary>Converts between floating-point element types with the rounding mode <paramref name="rounding"/>.</summary>
    /// <remarks>
    /// <para>
    /// Result: exact single rounding. Throws <see cref="ArgumentException"/> unless both element types are floating point
    /// and the reference's support matrix lists the mode for the conversion.
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::element_cast</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::element_cast")]
    public static tile<TDst, S> element_cast<TDst, TSrc, S>(in tile<TSrc, S> source, rounding_mode rounding)
        where TDst : struct
        where TSrc : struct
        where S : struct, IShape
    {
        TileCast.ValidateRounding<TSrc, TDst>(rounding);
        return CastElements<TDst, TSrc, S>(source, rounding);
    }

    /// <summary>Converts floating-point elements to an integral type with the saturation mode <paramref name="saturation"/>.</summary>
    /// <remarks>
    /// <para>
    /// Result: rounds toward zero. <see cref="saturation_mode.saturate_finite"/> gives the nearest integer value and 0 for NaN;
    /// <see cref="saturation_mode.saturate_none"/> leaves those undefined in CUDA and gives the same here. No effect for
    /// <see cref="bool"/>. Throws <see cref="ArgumentException"/> unless the source is floating point (not a restricted
    /// type) and the destination integral.
    /// </para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::element_cast</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::element_cast")]
    public static tile<TDst, S> element_cast<TDst, TSrc, S>(in tile<TSrc, S> source, saturation_mode saturation)
        where TDst : struct
        where TSrc : struct
        where S : struct, IShape
    {
        TileCast.ValidateSaturation<TSrc, TDst>(saturation);
        return CastElements<TDst, TSrc, S>(source, rounding: null);
    }

    private static tile<TDst, S> CastElements<TDst, TSrc, S>(in tile<TSrc, S> source, rounding_mode? rounding)
        where TDst : struct
        where TSrc : struct
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new TDst[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileCast.Convert<TSrc, TDst>(source[i], rounding);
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
        where TDst : struct
        where TSrc : struct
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
            result[i] = Unsafe.BitCast<TSrc, TDst>(source[i]);
        }

        return new tile<TDst, S>(result);
    }
}
