using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class wmma
{
    private const string LoadCallName = "nvcuda::wmma::load_matrix_sync";
    private const string StoreCallName = "nvcuda::wmma::store_matrix_sync";

    /// <summary>Cooperatively loads a <see cref="matrix_a"/> fragment across all 32 lanes of the warp.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> must be a multiple of 16 bytes (8 for <see cref="Half"/>/<see cref="BFloat16"/>, 2 for
    /// <see cref="double"/>, 16 for <see cref="byte"/>/<see cref="sbyte"/>). CUDA also requires <paramref name="mptr"/>
    /// to be aligned to 32 bytes; that is not checked because managed arrays and <c>sharedArray</c> (16-byte aligned)
    /// cannot guarantee 32-byte alignment.
    /// </para>
    /// <para>Result: exact copy of the addressed matrix elements into the fragment's lane-to-element mapping. Throws <see cref="ArgumentException"/> for unaligned <paramref name="ldm"/>, or <see cref="InvalidOperationException"/> if fewer than 32 lanes arrive or lanes disagree on <paramref name="mptr"/> or <paramref name="ldm"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>); PTX ISA 9.5, "Matrix Fragments for WMMA".</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync<TShape, T, TLayout>(
        ref fragment<matrix_a, TShape, T, TLayout> a,
        ref readonly T mptr,
        uint ldm)
        where TShape : struct
        where T : unmanaged
        where TLayout : struct
    {
        FragmentInfo.EnsureNonPackedOperandType<T>();
        LoadMatrixCore(ref a, in mptr, ldm);
    }

    /// <summary>Cooperatively loads a <see cref="matrix_b"/> fragment across all 32 lanes of the warp.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> must be a multiple of 16 bytes (8 for <see cref="Half"/>/<see cref="BFloat16"/>, 2 for
    /// <see cref="double"/>, 16 for <see cref="byte"/>/<see cref="sbyte"/>). CUDA also requires <paramref name="mptr"/>
    /// to be aligned to 32 bytes; that is not checked because managed arrays and <c>sharedArray</c> (16-byte aligned)
    /// cannot guarantee 32-byte alignment.
    /// </para>
    /// <para>Result: exact copy of the addressed matrix elements into the fragment's lane-to-element mapping. Throws <see cref="ArgumentException"/> for unaligned <paramref name="ldm"/>, or <see cref="InvalidOperationException"/> if fewer than 32 lanes arrive or lanes disagree on <paramref name="mptr"/> or <paramref name="ldm"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>); PTX ISA 9.5, "Matrix Fragments for WMMA".</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync<TShape, T, TLayout>(
        ref fragment<matrix_b, TShape, T, TLayout> a,
        ref readonly T mptr,
        uint ldm)
        where TShape : struct
        where T : unmanaged
        where TLayout : struct
    {
        FragmentInfo.EnsureNonPackedOperandType<T>();
        LoadMatrixCore(ref a, in mptr, ldm);
    }

    /// <summary>Cooperatively loads a TF32 <see cref="matrix_a"/> fragment (<c>m16n16k8</c>) from <see cref="float"/> memory across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> must be a multiple of 4 floats (16 bytes). Elements are copied verbatim; callers apply
    /// <see cref="CudaCalls.__float_to_tf32"/> before multiplying when TF32 rounding is desired. CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact bit copy of the addressed <see cref="float"/> values into the fragment storage slots.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync<TLayout>(
        ref fragment<matrix_a, m16n16k8, precision_tf32, TLayout> a,
        ref readonly float mptr,
        uint ldm)
        where TLayout : struct =>
        LoadTf32MatrixCore(ref a, in mptr, ldm);

    /// <summary>Cooperatively loads a TF32 <see cref="matrix_b"/> fragment (<c>m16n16k8</c>) from <see cref="float"/> memory across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> must be a multiple of 4 floats (16 bytes). Elements are copied verbatim; callers apply
    /// <see cref="CudaCalls.__float_to_tf32"/> before multiplying when TF32 rounding is desired. CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact bit copy of the addressed <see cref="float"/> values into the fragment storage slots.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync<TLayout>(
        ref fragment<matrix_b, m16n16k8, precision_tf32, TLayout> a,
        ref readonly float mptr,
        uint ldm)
        where TLayout : struct =>
        LoadTf32MatrixCore(ref a, in mptr, ldm);

    /// <summary>Cooperatively loads a row-major packed unsigned 4-bit <see cref="matrix_a"/> fragment (<c>m8n8k32</c>) across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> counts 4-bit elements (not words) and must be a multiple of 32 (16 bytes). CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact word copy read row by row, lowest nibble first.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync(
        ref fragment<matrix_a, m8n8k32, precision_u4, row_major> a,
        ref readonly uint mptr,
        uint ldm) =>
        LoadPackedU4Core(ref a, in mptr, ldm, NibblesPerWord);

    /// <summary>Cooperatively loads a column-major packed unsigned 4-bit <see cref="matrix_b"/> fragment (<c>m8n8k32</c>) across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> counts 4-bit elements (not words) and must be a multiple of 32 (16 bytes). CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact word copy read column by column, lowest nibble first.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync(
        ref fragment<matrix_b, m8n8k32, precision_u4, col_major> a,
        ref readonly uint mptr,
        uint ldm) =>
        LoadPackedU4Core(ref a, in mptr, ldm, NibblesPerWord);

    /// <summary>Cooperatively loads a row-major packed signed 4-bit <see cref="matrix_a"/> fragment (<c>m8n8k32</c>) across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> counts 4-bit elements (not words) and must be a multiple of 32 (16 bytes). CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact word copy read row by row, lowest nibble first.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync(
        ref fragment<matrix_a, m8n8k32, precision_s4, row_major> a,
        ref readonly int mptr,
        uint ldm) =>
        LoadPackedIntCore(ref a, in mptr, ldm, NibblesPerWord);

    /// <summary>Cooperatively loads a column-major packed signed 4-bit <see cref="matrix_b"/> fragment (<c>m8n8k32</c>) across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> counts 4-bit elements (not words) and must be a multiple of 32 (16 bytes). CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact word copy read column by column, lowest nibble first.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync(
        ref fragment<matrix_b, m8n8k32, precision_s4, col_major> a,
        ref readonly int mptr,
        uint ldm) =>
        LoadPackedIntCore(ref a, in mptr, ldm, NibblesPerWord);

    /// <summary>Cooperatively loads a row-major packed 1-bit binary <see cref="matrix_a"/> fragment (<c>m8n8k128</c>) across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> counts 1-bit elements (not words) and must be a multiple of 128 (16 bytes). CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact word copy read row by row, least significant bit first.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync(
        ref fragment<matrix_a, m8n8k128, precision_b1, row_major> a,
        ref readonly uint mptr,
        uint ldm) =>
        LoadPackedB1Core(ref a, in mptr, ldm, BitsPerWord);

    /// <summary>Cooperatively loads a column-major packed 1-bit binary <see cref="matrix_b"/> fragment (<c>m8n8k128</c>) across all 32 lanes.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> counts 1-bit elements (not words) and must be a multiple of 128 (16 bytes). CUDA's 32-byte
    /// <paramref name="mptr"/> alignment requirement is not checked because managed arrays and <c>sharedArray</c>
    /// (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact word copy read column by column, least significant bit first.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync(
        ref fragment<matrix_b, m8n8k128, precision_b1, col_major> a,
        ref readonly uint mptr,
        uint ldm) =>
        LoadPackedB1Core(ref a, in mptr, ldm, BitsPerWord);

    /// <summary>Cooperatively loads an <see cref="accumulator"/> fragment across all 32 lanes of the warp.</summary>
    /// <remarks>
    /// <para>
    /// <paramref name="ldm"/> must be a multiple of 16 bytes (8 for <see cref="Half"/>, 4 for <see cref="float"/> or
    /// <see cref="int"/>, 2 for <see cref="double"/>). CUDA's 32-byte <paramref name="mptr"/> alignment requirement is
    /// not checked because managed arrays and <c>sharedArray</c> (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact copy of the addressed matrix elements into the accumulator's lane-to-element mapping. Throws <see cref="ArgumentException"/> for unaligned <paramref name="ldm"/>, or <see cref="InvalidOperationException"/> if fewer than 32 lanes arrive or lanes disagree on <paramref name="mptr"/>, <paramref name="ldm"/>, or <paramref name="layout"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>load_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::load_matrix_sync")]
    public static void load_matrix_sync<TShape, T>(
        ref fragment<accumulator, TShape, T, no_layout> a,
        ref readonly T mptr,
        uint ldm,
        layout_t layout)
        where TShape : struct
        where T : unmanaged
    {
        var count = FragmentInfo.GetNumElements<accumulator, TShape, T>();
        var (rows, cols) = FragmentInfo.GetMatrixDims<accumulator, TShape>();
        var ldmMultiple = FragmentInfo.GetLdmMultiple<T>();
        ValidateLdm(ldm, ldmMultiple);
        var rowMajor = IsRowMajorLayout(layout);
        var kind = FragmentInfo.FragmentKind<accumulator, TShape, T>();
        var result = LoadElements(in mptr, count, rows, cols, ldm, rowMajor, layout, kind);
        a.WriteStorage(result);
    }

    /// <summary>Cooperatively stores an <see cref="accumulator"/> fragment across all 32 lanes of the warp.</summary>
    /// <remarks>
    /// <para>
    /// Writes strictly <c>m * n</c> elements and leaves stride gaps untouched. <paramref name="ldm"/> must be a multiple
    /// of 16 bytes (8 for <see cref="Half"/>, 4 for <see cref="float"/> or <see cref="int"/>, 2 for <see cref="double"/>).
    /// CUDA's 32-byte <paramref name="mptr"/> alignment requirement is not checked because managed arrays and
    /// <c>sharedArray</c> (16-byte aligned) cannot guarantee it.
    /// </para>
    /// <para>Result: exact copy of every accumulator element into the addressed layout without touching gap elements.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>store_matrix_sync</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::store_matrix_sync")]
    public static void store_matrix_sync<TShape, T>(
        ref T mptr,
        ref readonly fragment<accumulator, TShape, T, no_layout> a,
        uint ldm,
        layout_t layout)
        where TShape : struct
        where T : unmanaged
    {
        var count = FragmentInfo.GetNumElements<accumulator, TShape, T>();
        var (rows, cols) = FragmentInfo.GetMatrixDims<accumulator, TShape>();
        var ldmMultiple = FragmentInfo.GetLdmMultiple<T>();
        ValidateLdm(ldm, ldmMultiple);
        var rowMajor = IsRowMajorLayout(layout);
        var kind = FragmentInfo.FragmentKind<accumulator, TShape, T>();
        var storage = a.CopyStorage();
        StoreElements(ref mptr, storage, count, rows, cols, ldm, rowMajor, layout, kind);
    }

    /// <summary>Fills every storage element of the calling lane's fragment with <paramref name="v"/> (per lane, no warp barrier).</summary>
    /// <remarks>
    /// <para>Result: exact bit copy of <paramref name="v"/> into every slot of <see cref="fragment{TUse, TShape, T, TLayout}.x"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fill_fragment</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::fill_fragment")]
    public static void fill_fragment<TUse, TShape, T, TLayout>(
        ref fragment<TUse, TShape, T, TLayout> a,
        in T v)
        where TUse : struct
        where TShape : struct
        where T : unmanaged
        where TLayout : struct =>
        FillStorage(ref a, in v);

    /// <summary>Fills every storage element of a TF32 fragment with <paramref name="v"/> (per lane, no warp barrier).</summary>
    /// <remarks>
    /// <para>Result: exact bit copy of <paramref name="v"/> into every slot of <see cref="fragment{TUse, TShape, T, TLayout}.x"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fill_fragment</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::fill_fragment")]
    public static void fill_fragment<TUse, TLayout>(
        ref fragment<TUse, m16n16k8, precision_tf32, TLayout> a,
        in float v)
        where TUse : struct
        where TLayout : struct =>
        FillStorage(ref a, new precision_tf32(v));

    /// <summary>Fills the packed storage word of an unsigned 4-bit fragment with <paramref name="v"/> (per lane, no warp barrier).</summary>
    /// <remarks>
    /// <para>Result: exact bit copy of <paramref name="v"/> into every slot of <see cref="fragment{TUse, TShape, T, TLayout}.x"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fill_fragment</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::fill_fragment")]
    public static void fill_fragment<TUse, TLayout>(
        ref fragment<TUse, m8n8k32, precision_u4, TLayout> a,
        in uint v)
        where TUse : struct
        where TLayout : struct =>
        FillStorage(ref a, new precision_u4(v));

    /// <summary>Fills the packed storage word of a signed 4-bit fragment with <paramref name="v"/> (per lane, no warp barrier).</summary>
    /// <remarks>
    /// <para>Result: exact bit copy of <paramref name="v"/> into every slot of <see cref="fragment{TUse, TShape, T, TLayout}.x"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fill_fragment</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::fill_fragment")]
    public static void fill_fragment<TUse, TLayout>(
        ref fragment<TUse, m8n8k32, precision_s4, TLayout> a,
        in int v)
        where TUse : struct
        where TLayout : struct =>
        FillStorage(ref a, new precision_s4(v));

    /// <summary>Fills the packed storage word of a 1-bit binary fragment with <paramref name="v"/> (per lane, no warp barrier).</summary>
    /// <remarks>
    /// <para>Result: exact bit copy of <paramref name="v"/> into every slot of <see cref="fragment{TUse, TShape, T, TLayout}.x"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.5, "Warp Matrix Functions" (<c>fill_fragment</c>).</para>
    /// </remarks>
    [CudaName("nvcuda::wmma::fill_fragment")]
    public static void fill_fragment<TUse, TLayout>(
        ref fragment<TUse, m8n8k128, precision_b1, TLayout> a,
        in uint v)
        where TUse : struct
        where TLayout : struct =>
        FillStorage(ref a, new precision_b1(v));

    private static void LoadMatrixCore<TUse, TShape, T, TLayout>(
        ref fragment<TUse, TShape, T, TLayout> a,
        ref readonly T mptr,
        uint ldm)
        where TUse : struct
        where TShape : struct
        where T : unmanaged
        where TLayout : struct
    {
        var count = FragmentInfo.GetNumStorageElements<TUse, TShape, T>();
        var (rows, cols) = FragmentInfo.GetMatrixDims<TUse, TShape>();
        var rowMajor = FragmentInfo.IsRowMajor<TLayout>();
        var ldmMultiple = FragmentInfo.GetLdmMultiple<T>();
        ValidateLdm(ldm, ldmMultiple);
        var layout = rowMajor ? layout_t.mem_row_major : layout_t.mem_col_major;
        var kind = FragmentInfo.FragmentKind<TUse, TShape, T>();
        var result = LoadElements(in mptr, count, rows, cols, ldm, rowMajor, layout, kind);
        a.WriteStorage(result);
    }

    private static void LoadTf32MatrixCore<TUse, TLayout>(
        ref fragment<TUse, m16n16k8, precision_tf32, TLayout> a,
        ref readonly float mptr,
        uint ldm)
        where TUse : struct
        where TLayout : struct
    {
        var count = FragmentInfo.GetNumStorageElements<TUse, m16n16k8, precision_tf32>();
        var (rows, cols) = FragmentInfo.GetMatrixDims<TUse, m16n16k8>();
        var rowMajor = FragmentInfo.IsRowMajor<TLayout>();
        ValidateLdm(ldm, FragmentInfo.GetLdmMultiple<precision_tf32>());
        var layout = rowMajor ? layout_t.mem_row_major : layout_t.mem_col_major;
        var kind = FragmentInfo.FragmentKind<TUse, m16n16k8, precision_tf32>();
        var raw = LoadElements(in mptr, count, rows, cols, ldm, rowMajor, layout, kind);
        ReadOnlySpan<float> src = raw;
        Storage16<precision_tf32> dst = default;
        Span<precision_tf32> dstSpan = dst;
        for (var i = 0; i < count; i++)
        {
            dstSpan[i] = new precision_tf32(src[i]);
        }

        a.WriteStorage(dst);
    }

    private static void LoadPackedU4Core<TUse, TLayout>(
        ref fragment<TUse, m8n8k32, precision_u4, TLayout> a,
        ref readonly uint mptr,
        uint ldm,
        int elementsPerWord)
        where TUse : struct
        where TLayout : struct
    {
        _ = FragmentInfo.GetNumStorageElements<TUse, m8n8k32, precision_u4>();
        var rowMajor = FragmentInfo.IsRowMajor<TLayout>();
        ValidateLdm(ldm, FragmentInfo.GetLdmMultiple<precision_u4>());
        var layout = rowMajor ? layout_t.mem_row_major : layout_t.mem_col_major;
        var kind = FragmentInfo.FragmentKind<TUse, m8n8k32, precision_u4>();
        var word = LoadPackedWord(in mptr, ldm, elementsPerWord, layout, kind);
        Storage16<precision_u4> dst = default;
        Span<precision_u4> span = dst;
        span[0] = new precision_u4(word);
        a.WriteStorage(dst);
    }

    private static void LoadPackedB1Core<TUse, TLayout>(
        ref fragment<TUse, m8n8k128, precision_b1, TLayout> a,
        ref readonly uint mptr,
        uint ldm,
        int elementsPerWord)
        where TUse : struct
        where TLayout : struct
    {
        _ = FragmentInfo.GetNumStorageElements<TUse, m8n8k128, precision_b1>();
        var rowMajor = FragmentInfo.IsRowMajor<TLayout>();
        ValidateLdm(ldm, FragmentInfo.GetLdmMultiple<precision_b1>());
        var layout = rowMajor ? layout_t.mem_row_major : layout_t.mem_col_major;
        var kind = FragmentInfo.FragmentKind<TUse, m8n8k128, precision_b1>();
        var word = LoadPackedWord(in mptr, ldm, elementsPerWord, layout, kind);
        Storage16<precision_b1> dst = default;
        Span<precision_b1> span = dst;
        span[0] = new precision_b1(word);
        a.WriteStorage(dst);
    }

    private static void LoadPackedIntCore<TUse, TLayout>(
        ref fragment<TUse, m8n8k32, precision_s4, TLayout> a,
        ref readonly int mptr,
        uint ldm,
        int elementsPerWord)
        where TUse : struct
        where TLayout : struct
    {
        _ = FragmentInfo.GetNumStorageElements<TUse, m8n8k32, precision_s4>();
        var rowMajor = FragmentInfo.IsRowMajor<TLayout>();
        ValidateLdm(ldm, FragmentInfo.GetLdmMultiple<precision_s4>());
        var layout = rowMajor ? layout_t.mem_row_major : layout_t.mem_col_major;
        var kind = FragmentInfo.FragmentKind<TUse, m8n8k32, precision_s4>();
        var word = LoadPackedWord(in mptr, ldm, elementsPerWord, layout, kind);
        Storage16<precision_s4> dst = default;
        Span<precision_s4> span = dst;
        span[0] = new precision_s4(word);
        a.WriteStorage(dst);
    }

    private static void FillStorage<TUse, TShape, T, TLayout>(
        ref fragment<TUse, TShape, T, TLayout> a,
        in T v)
        where TUse : struct
        where TShape : struct
        where T : unmanaged
        where TLayout : struct
    {
        var count = FragmentInfo.GetNumStorageElements<TUse, TShape, T>();
        Storage16<T> dst = default;
        Span<T> span = dst;
        span[..count].Fill(v);

        a.WriteStorage(dst);
    }

    private static unsafe Storage16<T> LoadElements<T>(
        ref readonly T mptr,
        int count,
        int rows,
        int cols,
        uint ldm,
        bool rowMajor,
        layout_t layout,
        int kind)
        where T : unmanaged
    {
        var thread = CudaThread.Current;
        fixed (T* pointer = &mptr)
        {
            MeetLoadStore(thread, LoadCallName, (ulong)(nuint)pointer, ldm, layout, kind);
            Storage16<T> dst = default;
            Span<T> span = dst;
            var total = rows * cols;
            for (var t = 0; t < count; t++)
            {
                var idx = ((t * WarpSize) + thread.Lane) % total;
                var row = idx / cols;
                var col = idx % cols;
                var offset = rowMajor ? ((long)row * ldm) + col : ((long)col * ldm) + row;
                span[t] = pointer[offset];
            }

            return dst;
        }
    }

    private static unsafe T LoadPackedWord<T>(
        ref readonly T mptr,
        uint ldm,
        int elementsPerWord,
        layout_t layout,
        int kind)
        where T : unmanaged
    {
        var thread = CudaThread.Current;
        fixed (T* pointer = &mptr)
        {
            MeetLoadStore(thread, LoadCallName, (ulong)(nuint)pointer, ldm, layout, kind);
            var line = thread.Lane / WordsPerSubByteLine;
            var wordInLine = thread.Lane % WordsPerSubByteLine;
            var offset = ((long)line * (ldm / (uint)elementsPerWord)) + wordInLine;
            return pointer[offset];
        }
    }

    private static unsafe void StoreElements<T>(
        ref T mptr,
        Storage16<T> storage,
        int count,
        int rows,
        int cols,
        uint ldm,
        bool rowMajor,
        layout_t layout,
        int kind)
        where T : unmanaged
    {
        var thread = CudaThread.Current;
        fixed (T* pointer = &mptr)
        {
            MeetLoadStore(thread, StoreCallName, (ulong)(nuint)pointer, ldm, layout, kind);
            ReadOnlySpan<T> span = storage;
            var total = rows * cols;
            for (var t = 0; t < count; t++)
            {
                var idx = (t * WarpSize) + thread.Lane;
                if (idx >= total)
                {
                    continue;
                }

                var row = idx / cols;
                var col = idx % cols;
                var offset = rowMajor ? ((long)row * ldm) + col : ((long)col * ldm) + row;
                pointer[offset] = span[t];
            }
        }
    }

    private static void MeetLoadStore(
        CudaThread thread,
        string call,
        ulong address,
        uint ldm,
        layout_t layout,
        int kind)
    {
        var args = new WarpLoadArgs(address, ldm, (int)layout, kind);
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
            if (other.Address != first.Address
                || other.Ldm != first.Ldm
                || other.Layout != first.Layout
                || other.Kind != first.Kind)
            {
                throw new InvalidOperationException(
                    $"{call}: lane {lane} disagrees with lane 0 on mptr, ldm, layout, or fragment type.");
            }
        }
    }

    private static void ValidateLdm(uint ldm, int multiple)
    {
        if (ldm % (uint)multiple != 0U)
        {
            throw new ArgumentException(
                $"Leading dimension {ldm} must be a multiple of {multiple} elements ({LdmAlignmentBytes} bytes).",
                nameof(ldm));
        }
    }

    private static bool IsRowMajorLayout(layout_t layout) =>
        layout switch
        {
            layout_t.mem_row_major => true,
            layout_t.mem_col_major => false,
            _ => throw new ArgumentOutOfRangeException(nameof(layout), layout, "Expected mem_row_major or mem_col_major."),
        };

    [StructLayout(LayoutKind.Auto)]
    private readonly struct WarpLoadArgs(ulong address, uint ldm, int layout, int kind)
    {
        public readonly ulong Address = address;
        public readonly uint Ldm = ldm;
        public readonly int Layout = layout;
        public readonly int Kind = kind;
    }
}
