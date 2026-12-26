using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class wmma
{
    private const string MmaCallName = "nvcuda::wmma::mma_sync";
    private const string BmmaCallName = "nvcuda::wmma::experimental::bmma_sync";

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="Half"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum <c>C[i,j] + sum_k A[i,k] * B[k,j]</c> rounded once to <see cref="float"/> nearest-even (subnormals kept; NaN, <c>+inf + -inf</c>, or <c>0 * inf</c> yield NaN; <c>-0</c> only when <c>C</c> and every product are <c>-0</c>). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="Half"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum <c>C[i,j] + sum_k A[i,k] * B[k,j]</c> rounded once to <see cref="float"/> nearest-even (subnormals kept; NaN, <c>+inf + -inf</c>, or <c>0 * inf</c> yield NaN; <c>-0</c> only when <c>C</c> and every product are <c>-0</c>; with <paramref name="satf"/>, <c>±inf</c> clamps to <c>±0x7F7FFFFF</c> and NaN yields <c>+0</c>). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => (double)v, static v => (double)v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="Half"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="Half"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => (double)v, static v => (double)v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="Half"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="Half"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => (double)v, static v => (double)v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="Half"/> inputs and <see cref="Half"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="Half"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, Half, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, Half, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="Half"/> inputs and <see cref="Half"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="Half"/> nearest-even (subnormals kept; with <paramref name="satf"/>, <c>±inf</c> clamps to <c>±0x7BFF</c> and NaN yields <c>+0</c>). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, Half, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, Half, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaHalf(ref d, in a, in b, in c, satf);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="Half"/> inputs and <see cref="Half"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="Half"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, Half, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, Half, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="Half"/> inputs and <see cref="Half"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="Half"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, Half, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, Half, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaHalf(ref d, in a, in b, in c, satf);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="Half"/> inputs and <see cref="Half"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="Half"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, Half, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, Half, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="Half"/> inputs and <see cref="Half"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="Half"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, Half, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, Half, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, Half, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaHalf(ref d, in a, in b, in c, satf);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="BFloat16"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, BFloat16, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, BFloat16, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="BFloat16"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, BFloat16, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, BFloat16, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => v.ToSingle(), static v => v.ToSingle(), static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="BFloat16"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, BFloat16, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, BFloat16, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="BFloat16"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, BFloat16, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, BFloat16, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => v.ToSingle(), static v => v.ToSingle(), static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="BFloat16"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, BFloat16, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, BFloat16, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="BFloat16"/> inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, float, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, BFloat16, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, BFloat16, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => v.ToSingle(), static v => v.ToSingle(), static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="byte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, byte, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, byte, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, int, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="byte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, byte, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, byte, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, int, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaInteger(ref d, in a, in b, in c, satf, static v => v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="byte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, byte, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, byte, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, int, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="byte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, byte, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, byte, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, int, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaInteger(ref d, in a, in b, in c, satf, static v => v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="byte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, byte, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, byte, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, int, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="byte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, byte, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, byte, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, int, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaInteger(ref d, in a, in b, in c, satf, static v => v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="sbyte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, sbyte, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, sbyte, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, int, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 16</c> <see cref="sbyte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k16, sbyte, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k16, sbyte, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k16, int, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaInteger(ref d, in a, in b, in c, satf, static v => v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="sbyte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, sbyte, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, sbyte, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, int, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>32 x 8 x 16</c> <see cref="sbyte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m32n8k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m32n8k16, sbyte, TLayoutA> a,
        ref readonly fragment<matrix_b, m32n8k16, sbyte, TLayoutB> b,
        ref readonly fragment<accumulator, m32n8k16, int, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaInteger(ref d, in a, in b, in c, satf, static v => v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="sbyte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, sbyte, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, sbyte, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, int, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 32 x 16</c> <see cref="sbyte"/> inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n32k16, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n32k16, sbyte, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n32k16, sbyte, TLayoutB> b,
        ref readonly fragment<accumulator, m8n32k16, int, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaInteger(ref d, in a, in b, in c, satf, static v => v, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 8</c> TF32 inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// Consumes the stored <see cref="float"/> values directly without re-rounding them; callers apply
    /// <see cref="CudaCalls.__float_to_tf32"/> beforehand (which follows <c>sm_90+</c> round-to-nearest-even
    /// <c>cvt.rn.tf32.f32</c>, whereas <c>sm_80+</c> <c>cvt.rna.tf32.f32</c> rounds ties away from zero).
    /// </para>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5 §§9.7.10.24, 9.7.14.4.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k8, float, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k8, precision_tf32, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k8, precision_tf32, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k8, float, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>16 x 16 x 8</c> TF32 inputs and <see cref="float"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// Consumes the stored <see cref="float"/> values directly without re-rounding them; callers apply
    /// <see cref="CudaCalls.__float_to_tf32"/> beforehand (which follows <c>sm_90+</c> round-to-nearest-even
    /// <c>cvt.rn.tf32.f32</c>, whereas <c>sm_80+</c> <c>cvt.rna.tf32.f32</c> rounds ties away from zero).
    /// </para>
    /// <para>Result: exact real sum rounded once to <see cref="float"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5 §§9.7.10.24, 9.7.14.4.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m16n16k8, float, no_layout> d,
        ref readonly fragment<matrix_a, m16n16k8, precision_tf32, TLayoutA> a,
        ref readonly fragment<matrix_b, m16n16k8, precision_tf32, TLayoutB> b,
        ref readonly fragment<accumulator, m16n16k8, float, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaFloat(ref d, in a, in b, in c, satf, static v => v._value, static v => v._value, static v => v);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 8 x 4</c> <see cref="double"/> inputs and <see cref="double"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// PTX ISA 9.5's WMMA table lists one accumulator register for <c>m8n8k4 .f64</c> while its example uses two; this
    /// library uses <c>m * n / 32 = 2</c> elements per lane.
    /// </para>
    /// <para>Result: exact real sum rounded once to <see cref="double"/> nearest-even (subnormals kept). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n8k4, double, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k4, double, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n8k4, double, TLayoutB> b,
        ref readonly fragment<accumulator, m8n8k4, double, no_layout> c)
        where TLayoutA : struct
        where TLayoutB : struct =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 8 x 4</c> <see cref="double"/> inputs and <see cref="double"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// PTX ISA 9.5's WMMA table lists one accumulator register for <c>m8n8k4 .f64</c> while its example uses two; this
    /// library uses <c>m * n / 32 = 2</c> elements per lane.
    /// </para>
    /// <para>Result: exact real sum rounded once to <see cref="double"/> nearest-even (subnormals kept; with <paramref name="satf"/>, <c>±inf</c> clamps to <c>±double.MaxValue</c> and NaN yields <c>+0</c>). Equal to a GPU where every product and partial sum in any order is exact in the accumulator type; otherwise only the documented minimum precision.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync<TLayoutA, TLayoutB>(
        ref fragment<accumulator, m8n8k4, double, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k4, double, TLayoutA> a,
        ref readonly fragment<matrix_b, m8n8k4, double, TLayoutB> b,
        ref readonly fragment<accumulator, m8n8k4, double, no_layout> c,
        bool satf)
        where TLayoutA : struct
        where TLayoutB : struct =>
        MmaDouble(ref d, in a, in b, in c, satf);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 8 x 32</c> packed unsigned 4-bit inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync(
        ref fragment<accumulator, m8n8k32, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k32, precision_u4, row_major> a,
        ref readonly fragment<matrix_b, m8n8k32, precision_u4, col_major> b,
        ref readonly fragment<accumulator, m8n8k32, int, no_layout> c) =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 8 x 32</c> packed unsigned 4-bit inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync(
        ref fragment<accumulator, m8n8k32, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k32, precision_u4, row_major> a,
        ref readonly fragment<matrix_b, m8n8k32, precision_u4, col_major> b,
        ref readonly fragment<accumulator, m8n8k32, int, no_layout> c,
        bool satf) =>
        MmaNibble(ref d, in a, in b, in c, satf, static v => v._value, static v => v._value, signed: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 8 x 32</c> packed signed 4-bit inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync(
        ref fragment<accumulator, m8n8k32, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k32, precision_s4, row_major> a,
        ref readonly fragment<matrix_b, m8n8k32, precision_s4, col_major> b,
        ref readonly fragment<accumulator, m8n8k32, int, no_layout> c) =>
        mma_sync(ref d, in a, in b, in c, satf: false);

    /// <summary>Computes <c>D = A * B + C</c> for <c>8 x 8 x 32</c> packed signed 4-bit inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum, or single end-of-sum clamp to <c>int.MinValue..int.MaxValue</c> when <paramref name="satf"/> is true.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>mma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::mma_sync")]
    public static void mma_sync(
        ref fragment<accumulator, m8n8k32, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k32, precision_s4, row_major> a,
        ref readonly fragment<matrix_b, m8n8k32, precision_s4, col_major> b,
        ref readonly fragment<accumulator, m8n8k32, int, no_layout> c,
        bool satf) =>
        MmaNibble(ref d, in a, in b, in c, satf, static v => unchecked((uint)v._value), static v => unchecked((uint)v._value), signed: true);

    /// <summary>Computes binary <c>D = popc(A op B) + C</c> for <c>8 x 8 x 128</c> packed 1-bit inputs and <see cref="int"/> accumulator across all 32 lanes.</summary>
    /// <remarks>
    /// <para>Result: exact 32-bit wrapping sum of set bits after <see cref="bmmaBitOp.bmmaBitOpXOR"/> or <see cref="bmmaBitOp.bmmaBitOpAND"/> added to <paramref name="c"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>experimental::bmma_sync</c>); PTX ISA 9.5, <c>wmma.mma.sync</c>.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::experimental::bmma_sync")]
    public static void bmma_sync(
        ref fragment<accumulator, m8n8k128, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k128, precision_b1, row_major> a,
        ref readonly fragment<matrix_b, m8n8k128, precision_b1, col_major> b,
        ref readonly fragment<accumulator, m8n8k128, int, no_layout> c,
        bmmaBitOp op = bmmaBitOp.bmmaBitOpXOR,
        bmmaAccumulateOp accum = bmmaAccumulateOp.bmmaAccumulateOpPOPC)
    {
        if (op != bmmaBitOp.bmmaBitOpXOR && op != bmmaBitOp.bmmaBitOpAND)
        {
            throw new ArgumentOutOfRangeException(nameof(op), op, "Expected bmmaBitOpXOR or bmmaBitOpAND.");
        }

        if (accum != bmmaAccumulateOp.bmmaAccumulateOpPOPC)
        {
            throw new ArgumentOutOfRangeException(nameof(accum), accum, "Expected bmmaAccumulateOpPOPC.");
        }

        var thread = CudaThread.Current;
        var kind = FragmentInfo.MmaKind<m8n8k128, int, row_major, col_major>();
        var exchange = MeetMma(thread, BmmaCallName, a.CopyStorage(), b.CopyStorage(), flag: false, (int)op, (int)accum, kind);
        var (_, n, _) = FragmentInfo.GetShape<m8n8k128>();
        var accCount = FragmentInfo.GetNumElements<accumulator, m8n8k128, int>();
        var cStorage = c.CopyStorage();
        ReadOnlySpan<int> cSpan = cStorage;
        Storage16<int> dst = default;
        Span<int> dstSpan = dst;
        for (var t = 0; t < accCount; t++)
        {
            var idx = (t * WarpSize) + thread.Lane;
            var row = idx / n;
            var col = idx % n;
            var popc = 0;
            for (var p = 0; p < WordsPerSubByteLine; p++)
            {
                var aw = ReadWord0(exchange.Values, (row * WordsPerSubByteLine) + p).A;
                var bw = ReadWord0(exchange.Values, (col * WordsPerSubByteLine) + p).B;
                var combined = op == bmmaBitOp.bmmaBitOpAND ? (aw._value & bw._value) : (aw._value ^ bw._value);
                popc += BitOperations.PopCount(combined);
            }

            dstSpan[t] = unchecked(cSpan[t] + popc);
        }

        d.WriteStorage(dst);
    }

    private static void MmaFloat<TShape, TA, TB, TLayoutA, TLayoutB>(
        ref fragment<accumulator, TShape, float, no_layout> d,
        ref readonly fragment<matrix_a, TShape, TA, TLayoutA> a,
        ref readonly fragment<matrix_b, TShape, TB, TLayoutB> b,
        ref readonly fragment<accumulator, TShape, float, no_layout> c,
        bool satf,
        Func<TA, double> toDoubleA,
        Func<TB, double> toDoubleB,
        Func<float, double> toDoubleC)
        where TShape : struct
        where TA : unmanaged
        where TB : unmanaged
        where TLayoutA : struct
        where TLayoutB : struct
    {
        var thread = CudaThread.Current;
        var kind = FragmentInfo.MmaKind<TShape, float, TLayoutA, TLayoutB>();
        var exchange = MeetMma(thread, MmaCallName, a.CopyStorage(), b.CopyStorage(), satf, 0, 0, kind);
        var (_, n, k) = FragmentInfo.GetShape<TShape>();
        var accCount = FragmentInfo.GetNumElements<accumulator, TShape, float>();
        var cStorage = c.CopyStorage();
        ReadOnlySpan<float> cSpan = cStorage;
        Storage16<float> dst = default;
        Span<float> dstSpan = dst;
        Span<double> aRow = stackalloc double[k];
        Span<double> bCol = stackalloc double[k];
        for (var t = 0; t < accCount; t++)
        {
            var idx = (t * WarpSize) + thread.Lane;
            GatherRowAndCol(exchange.Values, idx / n, idx % n, n, k, toDoubleA, toDoubleB, aRow, bCol);
            dstSpan[t] = ExactDot.ToSingle(toDoubleC(cSpan[t]), aRow, bCol, satf);
        }

        d.WriteStorage(dst);
    }

    private static void MmaHalf<TShape, TLayoutA, TLayoutB>(
        ref fragment<accumulator, TShape, Half, no_layout> d,
        ref readonly fragment<matrix_a, TShape, Half, TLayoutA> a,
        ref readonly fragment<matrix_b, TShape, Half, TLayoutB> b,
        ref readonly fragment<accumulator, TShape, Half, no_layout> c,
        bool satf)
        where TShape : struct
        where TLayoutA : struct
        where TLayoutB : struct
    {
        var thread = CudaThread.Current;
        var kind = FragmentInfo.MmaKind<TShape, Half, TLayoutA, TLayoutB>();
        var exchange = MeetMma(thread, MmaCallName, a.CopyStorage(), b.CopyStorage(), satf, 0, 0, kind);
        var (_, n, k) = FragmentInfo.GetShape<TShape>();
        var accCount = FragmentInfo.GetNumElements<accumulator, TShape, Half>();
        var cStorage = c.CopyStorage();
        ReadOnlySpan<Half> cSpan = cStorage;
        Storage16<Half> dst = default;
        Span<Half> dstSpan = dst;
        Span<double> aRow = stackalloc double[k];
        Span<double> bCol = stackalloc double[k];
        for (var t = 0; t < accCount; t++)
        {
            var idx = (t * WarpSize) + thread.Lane;
            GatherRowAndCol(exchange.Values, idx / n, idx % n, n, k, static v => (double)v, static v => (double)v, aRow, bCol);
            dstSpan[t] = ExactDot.ToHalf((double)cSpan[t], aRow, bCol, satf);
        }

        d.WriteStorage(dst);
    }

    private static void MmaDouble<TShape, TLayoutA, TLayoutB>(
        ref fragment<accumulator, TShape, double, no_layout> d,
        ref readonly fragment<matrix_a, TShape, double, TLayoutA> a,
        ref readonly fragment<matrix_b, TShape, double, TLayoutB> b,
        ref readonly fragment<accumulator, TShape, double, no_layout> c,
        bool satf)
        where TShape : struct
        where TLayoutA : struct
        where TLayoutB : struct
    {
        var thread = CudaThread.Current;
        var kind = FragmentInfo.MmaKind<TShape, double, TLayoutA, TLayoutB>();
        var exchange = MeetMma(thread, MmaCallName, a.CopyStorage(), b.CopyStorage(), satf, 0, 0, kind);
        var (_, n, k) = FragmentInfo.GetShape<TShape>();
        var accCount = FragmentInfo.GetNumElements<accumulator, TShape, double>();
        var cStorage = c.CopyStorage();
        ReadOnlySpan<double> cSpan = cStorage;
        Storage16<double> dst = default;
        Span<double> dstSpan = dst;
        Span<double> aRow = stackalloc double[k];
        Span<double> bCol = stackalloc double[k];
        for (var t = 0; t < accCount; t++)
        {
            var idx = (t * WarpSize) + thread.Lane;
            GatherRowAndCol(exchange.Values, idx / n, idx % n, n, k, static v => v, static v => v, aRow, bCol);
            dstSpan[t] = ExactDot.ToDouble(cSpan[t], aRow, bCol, satf);
        }

        d.WriteStorage(dst);
    }

    private static void MmaInteger<TShape, TA, TB, TLayoutA, TLayoutB>(
        ref fragment<accumulator, TShape, int, no_layout> d,
        ref readonly fragment<matrix_a, TShape, TA, TLayoutA> a,
        ref readonly fragment<matrix_b, TShape, TB, TLayoutB> b,
        ref readonly fragment<accumulator, TShape, int, no_layout> c,
        bool satf,
        Func<TA, long> toInt64A,
        Func<TB, long> toInt64B)
        where TShape : struct
        where TA : unmanaged
        where TB : unmanaged
        where TLayoutA : struct
        where TLayoutB : struct
    {
        var thread = CudaThread.Current;
        var kind = FragmentInfo.MmaKind<TShape, int, TLayoutA, TLayoutB>();
        var exchange = MeetMma(thread, MmaCallName, a.CopyStorage(), b.CopyStorage(), satf, 0, 0, kind);
        var (_, n, k) = FragmentInfo.GetShape<TShape>();
        var accCount = FragmentInfo.GetNumElements<accumulator, TShape, int>();
        var cStorage = c.CopyStorage();
        ReadOnlySpan<int> cSpan = cStorage;
        Storage16<int> dst = default;
        Span<int> dstSpan = dst;
        for (var t = 0; t < accCount; t++)
        {
            var idx = (t * WarpSize) + thread.Lane;
            var row = idx / n;
            var col = idx % n;
            var sum = (long)cSpan[t];
            for (var p = 0; p < k; p++)
            {
                var av = toInt64A(ReadA(exchange.Values, (row * k) + p));
                var bv = toInt64B(ReadB(exchange.Values, (p * n) + col));
                sum += av * bv;
            }

            dstSpan[t] = satf ? (int)Math.Clamp(sum, int.MinValue, int.MaxValue) : unchecked((int)sum);
        }

        d.WriteStorage(dst);
    }

    private static void MmaNibble<TA, TB>(
        ref fragment<accumulator, m8n8k32, int, no_layout> d,
        ref readonly fragment<matrix_a, m8n8k32, TA, row_major> a,
        ref readonly fragment<matrix_b, m8n8k32, TB, col_major> b,
        ref readonly fragment<accumulator, m8n8k32, int, no_layout> c,
        bool satf,
        Func<TA, uint> toWordA,
        Func<TB, uint> toWordB,
        bool signed)
        where TA : unmanaged
        where TB : unmanaged
    {
        var thread = CudaThread.Current;
        var kind = FragmentInfo.MmaKind<m8n8k32, int, row_major, col_major>();
        var exchange = MeetMma(thread, MmaCallName, a.CopyStorage(), b.CopyStorage(), satf, 0, 0, kind);
        var (_, n, _) = FragmentInfo.GetShape<m8n8k32>();
        var accCount = FragmentInfo.GetNumElements<accumulator, m8n8k32, int>();
        var cStorage = c.CopyStorage();
        ReadOnlySpan<int> cSpan = cStorage;
        Storage16<int> dst = default;
        Span<int> dstSpan = dst;
        for (var t = 0; t < accCount; t++)
        {
            var idx = (t * WarpSize) + thread.Lane;
            var row = idx / n;
            var col = idx % n;
            var sum = (long)cSpan[t];
            for (var p = 0; p < WordsPerSubByteLine; p++)
            {
                var aw = toWordA(ReadA(exchange.Values, (row * WordsPerSubByteLine) + p));
                var bw = toWordB(ReadB(exchange.Values, (col * WordsPerSubByteLine) + p));
                for (var nibble = 0; nibble < NibblesPerWord; nibble++)
                {
                    var av = ExtractNibble(aw, nibble, signed);
                    var bv = ExtractNibble(bw, nibble, signed);
                    sum += av * bv;
                }
            }

            dstSpan[t] = satf ? (int)Math.Clamp(sum, int.MinValue, int.MaxValue) : unchecked((int)sum);
        }

        d.WriteStorage(dst);
    }

    private static long ExtractNibble(uint word, int index, bool signed)
    {
        var raw = (int)((word >> (index * BitsPerNibble)) & 0xFU);
        return signed && (raw & 8) != 0 ? raw - 16 : raw;
    }

    private static void GatherRowAndCol<TA, TB>(
        WarpMmaArgs<TA, TB>[] values,
        int row,
        int col,
        int n,
        int k,
        Func<TA, double> toDoubleA,
        Func<TB, double> toDoubleB,
        Span<double> aRow,
        Span<double> bCol)
        where TA : unmanaged
        where TB : unmanaged
    {
        for (var p = 0; p < k; p++)
        {
            aRow[p] = toDoubleA(ReadA(values, (row * k) + p));
            bCol[p] = toDoubleB(ReadB(values, (p * n) + col));
        }
    }

    private static T ReadSmallest<T>(Storage16<T> storage, int slot)
        where T : unmanaged
    {
        ReadOnlySpan<T> span = storage;
        return span[slot];
    }

    private static TA ReadA<TA, TB>(WarpMmaArgs<TA, TB>[] values, int flatIndex)
        where TA : unmanaged
        where TB : unmanaged =>
        ReadSmallest(values[flatIndex % WarpSize].A, flatIndex / WarpSize);

    private static TB ReadB<TA, TB>(WarpMmaArgs<TA, TB>[] values, int flatIndex)
        where TA : unmanaged
        where TB : unmanaged =>
        ReadSmallest(values[flatIndex % WarpSize].B, flatIndex / WarpSize);

    private static WarpExchange<WarpMmaArgs<TA, TB>> MeetMma<TA, TB>(
        CudaThread thread,
        string call,
        Storage16<TA> a,
        Storage16<TB> b,
        bool flag,
        int op,
        int accum,
        int kind)
        where TA : unmanaged
        where TB : unmanaged
    {
        var args = new WarpMmaArgs<TA, TB>(a, b, flag, op, accum, kind);
        var exchange = thread.Block.MeetWarp(thread, call, uint.MaxValue, args);
        if (exchange.Lanes != uint.MaxValue)
        {
            throw new InvalidOperationException(
                $"{call}: requires all 32 lanes of the warp, but only 0x{exchange.Lanes:X8} arrived.");
        }

        var first = exchange.Values[0];
        for (var lane = 1; lane < WarpSize; lane++)
        {
            var other = exchange.Values[lane];
            if (other.Flag != first.Flag
                || other.Op != first.Op
                || other.Accum != first.Accum
                || other.Kind != first.Kind)
            {
                throw new InvalidOperationException(
                    $"{call}: lane {lane} disagrees with lane 0 on satf, op, accum, shape, layout, or accumulator type.");
            }
        }

        return exchange;
    }

    private static (precision_b1 A, precision_b1 B) ReadWord0(WarpMmaArgs<precision_b1, precision_b1>[] values, int wordIndex) =>
        (ReadSmallest(values[wordIndex].A, 0), ReadSmallest(values[wordIndex].B, 0));

    private readonly struct WarpMmaArgs<TA, TB>(
        Storage16<TA> a,
        Storage16<TB> b,
        bool flag,
        int op,
        int accum,
        int kind)
        where TA : unmanaged
        where TB : unmanaged
    {
        public readonly Storage16<TA> A = a;
        public readonly Storage16<TB> B = b;
        public readonly bool Flag = flag;
        public readonly int Op = op;
        public readonly int Accum = accum;
        public readonly int Kind = kind;
    }
}
