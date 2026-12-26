using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's warp matrix multiply-accumulate namespace (<c>nvcuda::wmma</c>): fragment types, loads, stores, fills, and warp-level matrix products.</summary>
/// <remarks>
/// <para>
/// CUDA leaves the lane-to-element mapping inside a fragment unspecified. Here, slot <c>t</c> of lane <c>L</c> holds
/// element <c>(t * 32 + L) mod (R * C)</c> of the <c>R x C</c> matrix read row by row (<c>m x k</c> for
/// <see cref="matrix_a"/>, <c>k x n</c> for <see cref="matrix_b"/>, <c>m x n</c> for <see cref="accumulator"/>). For
/// packed sub-byte types, the unit is the 32-bit storage word read row by row for <see cref="matrix_a"/> and column by
/// column for <see cref="matrix_b"/>, with the first element in the lowest bits. When an element appears in multiple
/// slots or lanes, stores and matrix products read the slot with the smallest <c>t * 32 + L</c>.
/// </para>
/// <para>Result: exact for documented fragment dimensions, storage counts, and element mapping.</para>
/// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions"; PTX ISA 9.5, "Matrix Fragments for WMMA".</para>
/// </remarks>
[CudaName("nvcuda::wmma")]
public static partial class wmma
{
    // UGG override: UGG7001
    // Why: these are the fixed hardware warp width, WMMA matrix dimensions, bit widths, and 16-byte leading-dimension alignment rules defined by CUDA and PTX ISA 9.5.
    private const int
        WarpSize = 32,
        MaxStorageElements = 16,
        LdmAlignmentBytes = 16,
        Dim4 = 4,
        Dim8 = 8,
        Dim16 = 16,
        Dim32 = 32,
        Dim128 = 128,
        BitsPerByte = 8,
        BitsPerNibble = 4,
        NibblesPerWord = 8,
        BitsPerWord = 32,
        WordsPerSubByteLine = 4;

    /// <summary>Marker selecting the left operand matrix (<c>A</c>, shape <c>m x k</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::matrix_a</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::matrix_a")]
    public readonly record struct matrix_a;

    /// <summary>Marker selecting the right operand matrix (<c>B</c>, shape <c>k x n</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::matrix_b</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::matrix_b")]
    public readonly record struct matrix_b;

    /// <summary>Marker selecting the accumulator or output matrix (<c>C</c> or <c>D</c>, shape <c>m x n</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::accumulator</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::accumulator")]
    public readonly record struct accumulator;

    /// <summary>Marker indicating a row-major matrix fragment layout.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::row_major</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::row_major")]
    public readonly record struct row_major;

    /// <summary>Marker indicating a column-major matrix fragment layout.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::col_major</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::col_major")]
    public readonly record struct col_major;

    /// <summary>Marker indicating no fixed fragment layout (used for <see cref="accumulator"/>; maps to CUDA <c>void</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fragment&lt;accumulator, ..., void&gt;</c>).</para>
    /// </remarks>
    [CudaName("void")]
    public readonly record struct no_layout;

    /// <summary>Shape marker for <c>m = 16, n = 16, k = 16</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("16, 16, 16")]
    public readonly record struct m16n16k16;

    /// <summary>Shape marker for <c>m = 32, n = 8, k = 16</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("32, 8, 16")]
    public readonly record struct m32n8k16;

    /// <summary>Shape marker for <c>m = 8, n = 32, k = 16</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("8, 32, 16")]
    public readonly record struct m8n32k16;

    /// <summary>Shape marker for <c>m = 16, n = 16, k = 8</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("16, 16, 8")]
    public readonly record struct m16n16k8;

    /// <summary>Shape marker for <c>m = 8, n = 8, k = 4</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("8, 8, 4")]
    public readonly record struct m8n8k4;

    /// <summary>Shape marker for <c>m = 8, n = 8, k = 32</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("8, 8, 32")]
    public readonly record struct m8n8k32;

    /// <summary>Shape marker for <c>m = 8, n = 8, k = 128</c>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions".</para>
    /// </remarks>
    [CudaName("8, 8, 128")]
    public readonly record struct m8n8k128;

    /// <summary>Element-type tag for TF32 fragments; each storage element in <c>x</c> wraps a <see cref="float"/>.</summary>
    /// <remarks>
    /// <para>
    /// PTX <c>sm_90+</c> <c>cvt.rn.tf32.f32</c> (used by <see cref="CudaCalls.__float_to_tf32"/>) rounds ties to even,
    /// whereas <c>sm_80+</c> <c>cvt.rna.tf32.f32</c> rounds ties away from zero.
    /// </para>
    /// <para>Result: exact 4-byte <see cref="float"/> storage wrapper.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::precision::tf32</c>); PTX ISA 9.5 §9.7.10.24.</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::precision::tf32")]
    [StructLayout(LayoutKind.Sequential, Size = sizeof(float))]
    [SuppressMessage(
        "Usage",
        "CA2225:Operator overloads have named alternates",
        Justification = "CUDA defines precision::tf32 as a fragment tag whose storage element is float; adding alternate names would invent non-CUDA public members.")]
    public readonly record struct precision_tf32
    {
        internal readonly float _value;

        internal precision_tf32(float value) => _value = value;

        /// <summary>Wraps a <see cref="float"/> storage element for a TF32 fragment.</summary>
        public static implicit operator precision_tf32(float value) => new(value);

        /// <summary>Reads the <see cref="float"/> storage element from a TF32 fragment.</summary>
        public static implicit operator float(precision_tf32 value) => value._value;
    }

    /// <summary>Element-type tag for packed unsigned 4-bit integer fragments; each storage word in <c>x</c> wraps a <see cref="uint"/> containing 8 elements, lowest nibble first.</summary>
    /// <remarks>
    /// <para>Result: exact 4-byte <see cref="uint"/> storage wrapper.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::experimental::precision::u4</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::experimental::precision::u4")]
    [StructLayout(LayoutKind.Sequential, Size = sizeof(uint))]
    [SuppressMessage(
        "Usage",
        "CA2225:Operator overloads have named alternates",
        Justification = "CUDA defines experimental::precision::u4 as a fragment tag whose storage element is uint; adding alternate names would invent non-CUDA public members.")]
    public readonly record struct precision_u4
    {
        internal readonly uint _value;

        internal precision_u4(uint value) => _value = value;

        /// <summary>Wraps a packed <see cref="uint"/> storage word for an unsigned 4-bit fragment.</summary>
        public static implicit operator precision_u4(uint value) => new(value);

        /// <summary>Reads the packed <see cref="uint"/> storage word from an unsigned 4-bit fragment.</summary>
        public static implicit operator uint(precision_u4 value) => value._value;
    }

    /// <summary>Element-type tag for packed signed 4-bit integer fragments; each storage word in <c>x</c> wraps an <see cref="int"/> containing 8 two's-complement nibbles, lowest nibble first.</summary>
    /// <remarks>
    /// <para>Result: exact 4-byte <see cref="int"/> storage wrapper.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::experimental::precision::s4</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::experimental::precision::s4")]
    [StructLayout(LayoutKind.Sequential, Size = sizeof(int))]
    [SuppressMessage(
        "Usage",
        "CA2225:Operator overloads have named alternates",
        Justification = "CUDA defines experimental::precision::s4 as a fragment tag whose storage element is int; adding alternate names would invent non-CUDA public members.")]
    public readonly record struct precision_s4
    {
        internal readonly int _value;

        internal precision_s4(int value) => _value = value;

        /// <summary>Wraps a packed <see cref="int"/> storage word for a signed 4-bit fragment.</summary>
        public static implicit operator precision_s4(int value) => new(value);

        /// <summary>Reads the packed <see cref="int"/> storage word from a signed 4-bit fragment.</summary>
        public static implicit operator int(precision_s4 value) => value._value;
    }

    /// <summary>Element-type tag for packed 1-bit binary fragments; each storage word in <c>x</c> wraps a <see cref="uint"/> containing 32 bits, least significant bit first.</summary>
    /// <remarks>
    /// <para>Result: exact 4-byte <see cref="uint"/> storage wrapper.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::experimental::precision::b1</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::experimental::precision::b1")]
    [StructLayout(LayoutKind.Sequential, Size = sizeof(uint))]
    [SuppressMessage(
        "Usage",
        "CA2225:Operator overloads have named alternates",
        Justification = "CUDA defines experimental::precision::b1 as a fragment tag whose storage element is uint; adding alternate names would invent non-CUDA public members.")]
    public readonly record struct precision_b1
    {
        internal readonly uint _value;

        internal precision_b1(uint value) => _value = value;

        /// <summary>Wraps a packed <see cref="uint"/> storage word for a 1-bit binary fragment.</summary>
        public static implicit operator precision_b1(uint value) => new(value);

        /// <summary>Reads the packed <see cref="uint"/> storage word from a 1-bit binary fragment.</summary>
        public static implicit operator uint(precision_b1 value) => value._value;
    }

    /// <summary>Memory layout selector for <see cref="accumulator"/> loads and stores.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::layout_t</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::layout_t")]
    public enum layout_t
    {
        /// <summary>Matrix rows are contiguous in memory (<c>mptr[r * ldm + c]</c>).</summary>
        [CudaName("nvcuda::wmma::mem_row_major")]
        mem_row_major = 0,

        /// <summary>Matrix columns are contiguous in memory (<c>mptr[c * ldm + r]</c>).</summary>
        [CudaName("nvcuda::wmma::mem_col_major")]
        mem_col_major = 1,
    }

    /// <summary>Bitwise combination operation for <see cref="bmma_sync"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::experimental::bmmaBitOp</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::experimental::bmmaBitOp")]
    public enum bmmaBitOp
    {
        /// <summary>Bitwise exclusive OR followed by population count.</summary>
        [CudaName("nvcuda::wmma::experimental::bmmaBitOpXOR")]
        bmmaBitOpXOR = 1,

        /// <summary>Bitwise AND followed by population count.</summary>
        [CudaName("nvcuda::wmma::experimental::bmmaBitOpAND")]
        bmmaBitOpAND = 2,
    }

    /// <summary>Accumulation operation for <see cref="bmma_sync"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>nvcuda::wmma::experimental::bmmaAccumulateOp</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::experimental::bmmaAccumulateOp")]
    public enum bmmaAccumulateOp
    {
        /// <summary>Accumulate the count of set bits produced by the bitwise operation.</summary>
        [CudaName("nvcuda::wmma::experimental::bmmaAccumulateOpPOPC")]
        bmmaAccumulateOpPOPC = 1,
    }

    /// <summary>Per-lane storage for a warp-distributed matrix tile (<c>nvcuda::wmma::fragment</c>).</summary>
    /// <typeparam name="TUse">Role marker: <see cref="matrix_a"/>, <see cref="matrix_b"/>, or <see cref="accumulator"/>.</typeparam>
    /// <typeparam name="TShape">Shape marker (<see cref="m16n16k16"/>, <see cref="m32n8k16"/>, <see cref="m8n32k16"/>, <see cref="m16n16k8"/>, <see cref="m8n8k4"/>, <see cref="m8n8k32"/>, or <see cref="m8n8k128"/>).</typeparam>
    /// <typeparam name="T">Element type or precision tag (<see cref="Half"/>, <see cref="BFloat16"/>, <see cref="float"/>, <see cref="double"/>, <see cref="int"/>, <see cref="byte"/>, <see cref="sbyte"/>, <see cref="precision_tf32"/>, <see cref="precision_u4"/>, <see cref="precision_s4"/>, or <see cref="precision_b1"/>).</typeparam>
    /// <typeparam name="TLayout">Layout marker (<see cref="row_major"/>, <see cref="col_major"/>, or <see cref="no_layout"/>).</typeparam>
    /// <remarks>
    /// <para>
    /// PTX ISA 9.5's WMMA fragment table lists one register for the <c>m8n8k4 .f64</c> accumulator while its example uses
    /// two; this library follows <c>m * n / 32 = 2</c>.
    /// </para>
    /// <para>Result: exact element and storage counts for every documented combination; deterministic lane-to-element mapping <c>(t * 32 + lane) mod (R * C)</c> (word-based for sub-byte types).</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions"; PTX ISA 9.5, "Matrix Fragments for WMMA".</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::fragment")]
    public struct fragment<TUse, TShape, T, TLayout> : IEquatable<fragment<TUse, TShape, T, TLayout>>
        where TUse : struct
        where TShape : struct
        where T : unmanaged
        where TLayout : struct
    {
        private Storage16<T> _data;

        /// <summary>Gets the number of matrix elements held per lane in this fragment.</summary>
        /// <remarks>
        /// <para>Result: exact (equals <c>m * n / 32</c> for accumulators, and documented element counts for operand fragments including 8 for 4-bit and 32 for 1-bit).</para>
        /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions"; PTX ISA 9.5, "Matrix Fragments for WMMA".</para>
        /// </remarks>
        [CudaName("num_elements")]
        public static int num_elements => FragmentInfo.GetNumElements<TUse, TShape, T>();

        /// <summary>Gets the number of storage elements exposed in <see cref="x"/>.</summary>
        /// <remarks>
        /// <para>Result: exact (equals <see cref="x"/>.<see cref="Span{T}.Length"/>; 1 for packed sub-byte operand fragments).</para>
        /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>num_storage_elements</c>).</para>
        /// </remarks>
        [CudaName("num_storage_elements")]
        public static int num_storage_elements => FragmentInfo.GetNumStorageElements<TUse, TShape, T>();

        /// <summary>Gets this lane's fragment storage elements.</summary>
        /// <remarks>
        /// <para>Result: exact span of length <see cref="num_storage_elements"/> backed inline in the fragment value.</para>
        /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fragment::x</c>).</para>
        /// </remarks>
        [CudaName("x")]
        [UnscopedRef]
        public Span<T> x
        {
            get
            {
                Span<T> span = _data;
                return span[..num_storage_elements];
            }
        }

        internal readonly Storage16<T> CopyStorage() => _data;

        internal void WriteStorage(Storage16<T> source) => _data = source;

        /// <summary>Compares the active storage elements of two fragments for equality.</summary>
        public readonly bool Equals(fragment<TUse, TShape, T, TLayout> other)
        {
            ReadOnlySpan<T> left = _data;
            ReadOnlySpan<T> right = other._data;
            var count = num_storage_elements;
            var comparer = EqualityComparer<T>.Default;
            for (var i = 0; i < count; i++)
            {
                if (!comparer.Equals(left[i], right[i]))
                {
                    return false;
                }
            }

            return true;
        }

        /// <inheritdoc/>
        public readonly override bool Equals(object? obj) =>
            obj is fragment<TUse, TShape, T, TLayout> other && Equals(other);

        /// <inheritdoc/>
        public readonly override int GetHashCode()
        {
            ReadOnlySpan<T> span = _data;
            var count = num_storage_elements;
            var hash = new HashCode();
            foreach (ref readonly var item in span[..count])
            {
                hash.Add(item);
            }

            return hash.ToHashCode();
        }

        /// <summary>Checks whether two fragments have equal active storage elements.</summary>
        public static bool operator ==(fragment<TUse, TShape, T, TLayout> left, fragment<TUse, TShape, T, TLayout> right) =>
            left.Equals(right);

        /// <summary>Checks whether two fragments differ in any active storage element.</summary>
        public static bool operator !=(fragment<TUse, TShape, T, TLayout> left, fragment<TUse, TShape, T, TLayout> right) =>
            !left.Equals(right);
    }

    [InlineArray(MaxStorageElements)]
    internal struct Storage16<T>
        where T : unmanaged
    {
        private T _element0;
    }

    private static class FragmentInfo
    {
        public static int GetNumElements<TUse, TShape, T>()
            where TUse : struct
            where TShape : struct
            where T : unmanaged =>
            GetCounts<TUse, TShape, T>().Elements;

        public static int GetNumStorageElements<TUse, TShape, T>()
            where TUse : struct
            where TShape : struct
            where T : unmanaged =>
            GetCounts<TUse, TShape, T>().Storage;

        public static (int M, int N, int K) GetShape<TShape>()
            where TShape : struct
        {
            if (typeof(TShape) == typeof(m16n16k16))
            {
                return (Dim16, Dim16, Dim16);
            }

            if (typeof(TShape) == typeof(m32n8k16))
            {
                return (Dim32, Dim8, Dim16);
            }

            if (typeof(TShape) == typeof(m8n32k16))
            {
                return (Dim8, Dim32, Dim16);
            }

            if (typeof(TShape) == typeof(m16n16k8))
            {
                return (Dim16, Dim16, Dim8);
            }

            if (typeof(TShape) == typeof(m8n8k4))
            {
                return (Dim8, Dim8, Dim4);
            }

            if (typeof(TShape) == typeof(m8n8k32))
            {
                return (Dim8, Dim8, Dim32);
            }

            if (typeof(TShape) == typeof(m8n8k128))
            {
                return (Dim8, Dim8, Dim128);
            }

            throw new NotSupportedException($"Unsupported WMMA shape: {typeof(TShape).Name}.");
        }

        public static (int Rows, int Cols) GetMatrixDims<TUse, TShape>()
            where TUse : struct
            where TShape : struct
        {
            var (m, n, k) = GetShape<TShape>();
            if (typeof(TUse) == typeof(matrix_a))
            {
                return (m, k);
            }

            if (typeof(TUse) == typeof(matrix_b))
            {
                return (k, n);
            }

            if (typeof(TUse) == typeof(accumulator))
            {
                return (m, n);
            }

            throw new NotSupportedException($"Unsupported WMMA fragment use: {typeof(TUse).Name}.");
        }

        public static int GetLdmMultiple<T>()
            where T : unmanaged
        {
            if (typeof(T) == typeof(precision_b1))
            {
                return LdmAlignmentBytes * BitsPerByte;
            }

            if (typeof(T) == typeof(precision_u4) || typeof(T) == typeof(precision_s4))
            {
                return LdmAlignmentBytes * BitsPerByte / BitsPerNibble;
            }

            if (typeof(T) == typeof(precision_tf32))
            {
                return LdmAlignmentBytes / sizeof(float);
            }

            return LdmAlignmentBytes / Unsafe.SizeOf<T>();
        }

        public static int FragmentKind<TUse, TShape, T>()
            where TUse : struct
            where TShape : struct
            where T : unmanaged =>
            (UseId<TUse>() << 8) | (ShapeId<TShape>() << 4) | ElementId<T>();

        public static int MmaKind<TShape, TAcc, TLayoutA, TLayoutB>()
            where TShape : struct
            where TAcc : unmanaged
            where TLayoutA : struct
            where TLayoutB : struct =>
            (ShapeId<TShape>() << 8) | (ElementId<TAcc>() << 4) | (LayoutId<TLayoutA>() << 2) | LayoutId<TLayoutB>();

        public static bool IsRowMajor<TLayout>()
            where TLayout : struct
        {
            if (typeof(TLayout) == typeof(row_major))
            {
                return true;
            }

            if (typeof(TLayout) == typeof(col_major))
            {
                return false;
            }

            throw new NotSupportedException($"Unsupported WMMA operand layout: {typeof(TLayout).Name}.");
        }

        public static void EnsureNonPackedOperandType<T>()
            where T : unmanaged
        {
            if (typeof(T) != typeof(Half)
                && typeof(T) != typeof(BFloat16)
                && typeof(T) != typeof(byte)
                && typeof(T) != typeof(sbyte)
                && typeof(T) != typeof(double))
            {
                throw new NotSupportedException($"Unsupported WMMA operand element type for this overload: {typeof(T).Name}.");
            }
        }

        private static (int Elements, int Storage) GetCounts<TUse, TShape, T>()
            where TUse : struct
            where TShape : struct
            where T : unmanaged
        {
            var (m, n, k) = GetShape<TShape>();
            var is16x16x16Family = typeof(TShape) == typeof(m16n16k16)
                || typeof(TShape) == typeof(m32n8k16)
                || typeof(TShape) == typeof(m8n32k16);

            if (typeof(TUse) == typeof(accumulator))
            {
                return GetAccumulatorCounts<TShape, T>(m, n, is16x16x16Family);
            }

            if (typeof(TUse) != typeof(matrix_a) && typeof(TUse) != typeof(matrix_b))
            {
                throw new NotSupportedException($"Unsupported WMMA fragment use: {typeof(TUse).Name}.");
            }

            var total = typeof(TUse) == typeof(matrix_a) ? m * k : k * n;
            return GetOperandCounts<TShape, T>(total, is16x16x16Family);
        }

        private static (int Elements, int Storage) GetAccumulatorCounts<TShape, T>(int m, int n, bool is16x16x16Family)
            where TShape : struct
            where T : unmanaged
        {
            var valid = (is16x16x16Family && (typeof(T) == typeof(Half) || typeof(T) == typeof(float) || typeof(T) == typeof(int)))
                || (typeof(TShape) == typeof(m16n16k8) && typeof(T) == typeof(float))
                || (typeof(TShape) == typeof(m8n8k4) && typeof(T) == typeof(double))
                || ((typeof(TShape) == typeof(m8n8k32) || typeof(TShape) == typeof(m8n8k128)) && typeof(T) == typeof(int));

            if (!valid)
            {
                throw new NotSupportedException($"Unsupported WMMA accumulator fragment: ({typeof(TShape).Name}, {typeof(T).Name}).");
            }

            var count = m * n / WarpSize;
            return (count, count);
        }

        private static (int Elements, int Storage) GetOperandCounts<TShape, T>(int total, bool is16x16x16Family)
            where TShape : struct
            where T : unmanaged
        {
            if (is16x16x16Family && typeof(T) == typeof(Half))
            {
                return (Dim16, Dim16);
            }

            if (is16x16x16Family && (typeof(T) == typeof(BFloat16) || typeof(T) == typeof(byte) || typeof(T) == typeof(sbyte)))
            {
                var count = total / WarpSize;
                return (count, count);
            }

            if (typeof(TShape) == typeof(m16n16k8) && typeof(T) == typeof(precision_tf32))
            {
                var count = total / WarpSize;
                return (count, count);
            }

            if (typeof(TShape) == typeof(m8n8k4) && typeof(T) == typeof(double))
            {
                return (1, 1);
            }

            if (typeof(TShape) == typeof(m8n8k32) && (typeof(T) == typeof(precision_u4) || typeof(T) == typeof(precision_s4)))
            {
                return (NibblesPerWord, 1);
            }

            if (typeof(TShape) == typeof(m8n8k128) && typeof(T) == typeof(precision_b1))
            {
                return (BitsPerWord, 1);
            }

            throw new NotSupportedException($"Unsupported WMMA operand fragment: ({typeof(TShape).Name}, {typeof(T).Name}).");
        }

        private static int UseId<TUse>()
            where TUse : struct
        {
            if (typeof(TUse) == typeof(matrix_a))
            {
                return 1;
            }

            if (typeof(TUse) == typeof(matrix_b))
            {
                return 2;
            }

            if (typeof(TUse) == typeof(accumulator))
            {
                return 3;
            }

            throw new NotSupportedException($"Unsupported WMMA fragment use: {typeof(TUse).Name}.");
        }

        private static int ShapeId<TShape>()
            where TShape : struct
        {
            if (typeof(TShape) == typeof(m16n16k16))
            {
                return 1;
            }

            if (typeof(TShape) == typeof(m32n8k16))
            {
                return 2;
            }

            if (typeof(TShape) == typeof(m8n32k16))
            {
                return 3;
            }

            if (typeof(TShape) == typeof(m16n16k8))
            {
                return 4;
            }

            if (typeof(TShape) == typeof(m8n8k4))
            {
                return 5;
            }

            if (typeof(TShape) == typeof(m8n8k32))
            {
                return 6;
            }

            if (typeof(TShape) == typeof(m8n8k128))
            {
                return 7;
            }

            throw new NotSupportedException($"Unsupported WMMA shape: {typeof(TShape).Name}.");
        }

        private static int ElementId<T>()
            where T : unmanaged
        {
            if (typeof(T) == typeof(Half))
            {
                return 1;
            }

            if (typeof(T) == typeof(BFloat16))
            {
                return 2;
            }

            if (typeof(T) == typeof(float))
            {
                return 3;
            }

            if (typeof(T) == typeof(double))
            {
                return 4;
            }

            if (typeof(T) == typeof(int))
            {
                return 5;
            }

            if (typeof(T) == typeof(byte))
            {
                return 6;
            }

            if (typeof(T) == typeof(sbyte))
            {
                return 7;
            }

            if (typeof(T) == typeof(precision_tf32))
            {
                return 8;
            }

            if (typeof(T) == typeof(precision_u4))
            {
                return 9;
            }

            if (typeof(T) == typeof(precision_s4))
            {
                return 10;
            }

            if (typeof(T) == typeof(precision_b1))
            {
                return 11;
            }

            throw new NotSupportedException($"Unsupported WMMA element type: {typeof(T).Name}.");
        }

        private static int LayoutId<TLayout>()
            where TLayout : struct
        {
            if (typeof(TLayout) == typeof(row_major))
            {
                return 1;
            }

            if (typeof(TLayout) == typeof(col_major))
            {
                return 2;
            }

            throw new NotSupportedException($"Unsupported WMMA operand layout: {typeof(TLayout).Name}.");
        }
    }
}
