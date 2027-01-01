namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const int PairHighShift = sizeof(ushort) * 8;

    /// <summary>The half value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half __shfl_sync(uint mask, Half value, int srcLane) =>
        ShuffleHalf(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The half value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half __shfl_sync(uint mask, Half value, int srcLane, int width) =>
        ShuffleHalf(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The half value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half __shfl_up_sync(uint mask, Half value, uint delta) =>
        ShuffleHalf(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The half value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half __shfl_up_sync(uint mask, Half value, uint delta, int width) =>
        ShuffleHalf(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The half value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half __shfl_down_sync(uint mask, Half value, uint delta) =>
        ShuffleHalf(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The half value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half __shfl_down_sync(uint mask, Half value, uint delta, int width) =>
        ShuffleHalf(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The half value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half __shfl_xor_sync(uint mask, Half value, int laneMask) =>
        ShuffleHalf(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The half value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half __shfl_xor_sync(uint mask, Half value, int laneMask, int width) =>
        ShuffleHalf(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The Half2 value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half2 __shfl_sync(uint mask, Half2 value, int srcLane) =>
        ShuffleHalf2(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The Half2 value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static Half2 __shfl_sync(uint mask, Half2 value, int srcLane, int width) =>
        ShuffleHalf2(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The Half2 value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half2 __shfl_up_sync(uint mask, Half2 value, uint delta) =>
        ShuffleHalf2(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The Half2 value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static Half2 __shfl_up_sync(uint mask, Half2 value, uint delta, int width) =>
        ShuffleHalf2(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The Half2 value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half2 __shfl_down_sync(uint mask, Half2 value, uint delta) =>
        ShuffleHalf2(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The Half2 value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static Half2 __shfl_down_sync(uint mask, Half2 value, uint delta, int width) =>
        ShuffleHalf2(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The Half2 value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half2 __shfl_xor_sync(uint mask, Half2 value, int laneMask) =>
        ShuffleHalf2(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The Half2 value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____HALF__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static Half2 __shfl_xor_sync(uint mask, Half2 value, int laneMask, int width) =>
        ShuffleHalf2(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The bfloat16 value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16 __shfl_sync(uint mask, BFloat16 value, int srcLane) =>
        ShuffleBFloat16(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16 __shfl_sync(uint mask, BFloat16 value, int srcLane, int width) =>
        ShuffleBFloat16(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The bfloat16 value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16 __shfl_up_sync(uint mask, BFloat16 value, uint delta) =>
        ShuffleBFloat16(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16 __shfl_up_sync(uint mask, BFloat16 value, uint delta, int width) =>
        ShuffleBFloat16(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The bfloat16 value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16 __shfl_down_sync(uint mask, BFloat16 value, uint delta) =>
        ShuffleBFloat16(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16 __shfl_down_sync(uint mask, BFloat16 value, uint delta, int width) =>
        ShuffleBFloat16(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The bfloat16 value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16 __shfl_xor_sync(uint mask, BFloat16 value, int laneMask) =>
        ShuffleBFloat16(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The bfloat16 value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16 __shfl_xor_sync(uint mask, BFloat16 value, int laneMask, int width) =>
        ShuffleBFloat16(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The BFloat16x2 value of lane srcLane % 32, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16x2 __shfl_sync(uint mask, BFloat16x2 value, int srcLane) =>
        ShuffleBFloat16x2(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of lane srcLane % width of the caller's group of width lanes, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static BFloat16x2 __shfl_sync(uint mask, BFloat16x2 value, int srcLane, int width) =>
        ShuffleBFloat16x2(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The BFloat16x2 value of the lane delta below the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16x2 __shfl_up_sync(uint mask, BFloat16x2 value, uint delta) =>
        ShuffleBFloat16x2(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of the lane delta below the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static BFloat16x2 __shfl_up_sync(uint mask, BFloat16x2 value, uint delta, int width) =>
        ShuffleBFloat16x2(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The BFloat16x2 value of the lane delta above the caller's; the own value if that leaves the warp, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16x2 __shfl_down_sync(uint mask, BFloat16x2 value, uint delta) =>
        ShuffleBFloat16x2(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of the lane delta above the caller's; the own value if that leaves the group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static BFloat16x2 __shfl_down_sync(uint mask, BFloat16x2 value, uint delta, int width) =>
        ShuffleBFloat16x2(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The BFloat16x2 value of the lane whose number is the caller's XOR laneMask, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16x2 __shfl_xor_sync(uint mask, BFloat16x2 value, int laneMask) =>
        ShuffleBFloat16x2(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The BFloat16x2 value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group, preserving all bits.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact (bit-preserving, including NaN payloads and negative zero).</para>
    /// <para>Source: CUDA Math API 13.5, group__CUDA__MATH____BFLOAT16__MISC.html; PTX ISA 9.5, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static BFloat16x2 __shfl_xor_sync(uint mask, BFloat16x2 value, int laneMask, int width) =>
        ShuffleBFloat16x2(Shfl.Xor, mask, value, laneMask, width);

    private static Half ShuffleHalf(Shfl mode, uint mask, Half value, int operand, int width) =>
        BitConverter.UInt16BitsToHalf(Shuffle(mode, mask, BitConverter.HalfToUInt16Bits(value), operand, width, nameof(Half)));

    private static Half2 ShuffleHalf2(Shfl mode, uint mask, Half2 value, int operand, int width)
    {
        var packed = BitConverter.HalfToUInt16Bits(value.x) | ((uint)BitConverter.HalfToUInt16Bits(value.y) << PairHighShift);
        var shuffled = Shuffle(mode, mask, packed, operand, width, nameof(Half2));
        return new Half2(
            BitConverter.UInt16BitsToHalf((ushort)shuffled),
            BitConverter.UInt16BitsToHalf((ushort)(shuffled >> PairHighShift)));
    }

    private static BFloat16 ShuffleBFloat16(Shfl mode, uint mask, BFloat16 value, int operand, int width) =>
        new(Shuffle(mode, mask, value.Bits, operand, width, nameof(BFloat16)));

    private static BFloat16x2 ShuffleBFloat16x2(Shfl mode, uint mask, BFloat16x2 value, int operand, int width)
    {
        var packed = value.x.Bits | ((uint)value.y.Bits << PairHighShift);
        var shuffled = Shuffle(mode, mask, packed, operand, width, nameof(BFloat16x2));
        return new BFloat16x2(new BFloat16((ushort)shuffled), new BFloat16((ushort)(shuffled >> PairHighShift)));
    }
}
