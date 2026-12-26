using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Waits until every unfinished lane of the warp that the mask names has made this call.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Synchronization Function"; PTX ISA, bar.warp.sync.</para>
    /// </remarks>
    [CudaName("__syncwarp")]
    public static void __syncwarp(uint mask = uint.MaxValue)
    {
        var thread = CudaThread.Current;
        _ = thread.Block.MeetWarp(thread, "__syncwarp", mask, value: false);
    }

    /// <summary>The lanes of the calling thread's warp whose threads haven't finished, one bit each.</summary>
    /// <remarks>
    /// <para>It is a snapshot: another lane may exit right after it.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Active Mask"; PTX ISA, activemask.</para>
    /// </remarks>
    [CudaName("__activemask")]
    public static uint __activemask()
    {
        var thread = CudaThread.Current;
        return thread.Block.LiveLanes(thread.Warp);
    }

    /// <summary>1 if the predicate isn't 0 in every lane that takes part, else 0.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Vote Functions"; PTX ISA, vote.sync.</para>
    /// </remarks>
    [CudaName("__all_sync")]
    public static int __all_sync(uint mask, int predicate)
    {
        var (lanes, ballot) = Vote("__all_sync", mask, predicate);
        return ballot == lanes ? 1 : 0;
    }

    /// <summary>1 if the predicate isn't 0 in some lane that takes part, else 0.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Vote Functions"; PTX ISA, vote.sync.</para>
    /// </remarks>
    [CudaName("__any_sync")]
    public static int __any_sync(uint mask, int predicate) =>
        Vote("__any_sync", mask, predicate).Ballot != 0 ? 1 : 0;

    /// <summary>The lanes that take part and whose predicate isn't 0, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Vote Functions"; PTX ISA, vote.sync.</para>
    /// </remarks>
    [CudaName("__ballot_sync")]
    public static uint __ballot_sync(uint mask, int predicate) =>
        Vote("__ballot_sync", mask, predicate).Ballot;

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static int __shfl_sync(uint mask, int value, int srcLane) =>
        Shuffle(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static int __shfl_sync(uint mask, int value, int srcLane, int width) =>
        Shuffle(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static int __shfl_up_sync(uint mask, int value, uint delta) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static int __shfl_up_sync(uint mask, int value, uint delta, int width) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static int __shfl_down_sync(uint mask, int value, uint delta) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static int __shfl_down_sync(uint mask, int value, uint delta, int width) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static int __shfl_xor_sync(uint mask, int value, int laneMask) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static int __shfl_xor_sync(uint mask, int value, int laneMask, int width) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static uint __shfl_sync(uint mask, uint value, int srcLane) =>
        Shuffle(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static uint __shfl_sync(uint mask, uint value, int srcLane, int width) =>
        Shuffle(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static uint __shfl_up_sync(uint mask, uint value, uint delta) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static uint __shfl_up_sync(uint mask, uint value, uint delta, int width) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static uint __shfl_down_sync(uint mask, uint value, uint delta) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static uint __shfl_down_sync(uint mask, uint value, uint delta, int width) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static uint __shfl_xor_sync(uint mask, uint value, int laneMask) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static uint __shfl_xor_sync(uint mask, uint value, int laneMask, int width) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static long __shfl_sync(uint mask, long value, int srcLane) =>
        Shuffle(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static long __shfl_sync(uint mask, long value, int srcLane, int width) =>
        Shuffle(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static long __shfl_up_sync(uint mask, long value, uint delta) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static long __shfl_up_sync(uint mask, long value, uint delta, int width) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static long __shfl_down_sync(uint mask, long value, uint delta) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static long __shfl_down_sync(uint mask, long value, uint delta, int width) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static long __shfl_xor_sync(uint mask, long value, int laneMask) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static long __shfl_xor_sync(uint mask, long value, int laneMask, int width) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static ulong __shfl_sync(uint mask, ulong value, int srcLane) =>
        Shuffle(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static ulong __shfl_sync(uint mask, ulong value, int srcLane, int width) =>
        Shuffle(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static ulong __shfl_up_sync(uint mask, ulong value, uint delta) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static ulong __shfl_up_sync(uint mask, ulong value, uint delta, int width) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static ulong __shfl_down_sync(uint mask, ulong value, uint delta) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static ulong __shfl_down_sync(uint mask, ulong value, uint delta, int width) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static ulong __shfl_xor_sync(uint mask, ulong value, int laneMask) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static ulong __shfl_xor_sync(uint mask, ulong value, int laneMask, int width) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static float __shfl_sync(uint mask, float value, int srcLane) =>
        Shuffle(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static float __shfl_sync(uint mask, float value, int srcLane, int width) =>
        Shuffle(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static float __shfl_up_sync(uint mask, float value, uint delta) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static float __shfl_up_sync(uint mask, float value, uint delta, int width) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static float __shfl_down_sync(uint mask, float value, uint delta) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static float __shfl_down_sync(uint mask, float value, uint delta, int width) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static float __shfl_xor_sync(uint mask, float value, int laneMask) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static float __shfl_xor_sync(uint mask, float value, int laneMask, int width) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static double __shfl_sync(uint mask, double value, int srcLane) =>
        Shuffle(Shfl.Index, mask, value, srcLane, ThreadBlock.WarpSize);

    /// <summary>The value of lane srcLane % width of the caller's group of width lanes.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_sync")]
    public static double __shfl_sync(uint mask, double value, int srcLane, int width) =>
        Shuffle(Shfl.Index, mask, value, srcLane, width);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static double __shfl_up_sync(uint mask, double value, uint delta) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta below the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_up_sync")]
    public static double __shfl_up_sync(uint mask, double value, uint delta, int width) =>
        Shuffle(Shfl.Up, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static double __shfl_down_sync(uint mask, double value, uint delta) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), ThreadBlock.WarpSize);

    /// <summary>The value of the lane delta above the caller's; the own value if that leaves the group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of delta count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_down_sync")]
    public static double __shfl_down_sync(uint mask, double value, uint delta, int width) =>
        Shuffle(Shfl.Down, mask, value, unchecked((int)delta), width);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static double __shfl_xor_sync(uint mask, double value, int laneMask) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, ThreadBlock.WarpSize);

    /// <summary>The value of the lane whose number is the caller's XOR laneMask; the own value if that lane is in a later group.</summary>
    /// <remarks>
    /// <para>A value read from a lane that doesn't take part: CUDA leaves the value undefined; here all its bits are set. A width other than 1, 2, 4, 8, 16 or 32 throws <see cref="InvalidOperationException"/>. Only the low 5 bits of laneMask count.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Shuffle Functions"; PTX ISA, shfl.sync.</para>
    /// </remarks>
    [CudaName("__shfl_xor_sync")]
    public static double __shfl_xor_sync(uint mask, double value, int laneMask, int width) =>
        Shuffle(Shfl.Xor, mask, value, laneMask, width);

    /// <summary>The lanes that take part and whose value has the same bits as the caller's, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_any_sync")]
    public static uint __match_any_sync(uint mask, int value) =>
        MatchAny<int>(mask, unchecked((ulong)value));

    /// <summary>The lanes that take part, one bit each, if all their values have the same bits, else 0.</summary>
    /// <remarks>
    /// <para>pred becomes 1 if all values have the same bits, else 0.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_all_sync")]
    public static uint __match_all_sync(uint mask, int value, out int pred) =>
        MatchAll<int>(mask, unchecked((ulong)value), out pred);

    /// <summary>The lanes that take part and whose value has the same bits as the caller's, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_any_sync")]
    public static uint __match_any_sync(uint mask, uint value) =>
        MatchAny<uint>(mask, value);

    /// <summary>The lanes that take part, one bit each, if all their values have the same bits, else 0.</summary>
    /// <remarks>
    /// <para>pred becomes 1 if all values have the same bits, else 0.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_all_sync")]
    public static uint __match_all_sync(uint mask, uint value, out int pred) =>
        MatchAll<uint>(mask, value, out pred);

    /// <summary>The lanes that take part and whose value has the same bits as the caller's, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_any_sync")]
    public static uint __match_any_sync(uint mask, long value) =>
        MatchAny<long>(mask, unchecked((ulong)value));

    /// <summary>The lanes that take part, one bit each, if all their values have the same bits, else 0.</summary>
    /// <remarks>
    /// <para>pred becomes 1 if all values have the same bits, else 0.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_all_sync")]
    public static uint __match_all_sync(uint mask, long value, out int pred) =>
        MatchAll<long>(mask, unchecked((ulong)value), out pred);

    /// <summary>The lanes that take part and whose value has the same bits as the caller's, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_any_sync")]
    public static uint __match_any_sync(uint mask, ulong value) =>
        MatchAny<ulong>(mask, value);

    /// <summary>The lanes that take part, one bit each, if all their values have the same bits, else 0.</summary>
    /// <remarks>
    /// <para>pred becomes 1 if all values have the same bits, else 0.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_all_sync")]
    public static uint __match_all_sync(uint mask, ulong value, out int pred) =>
        MatchAll<ulong>(mask, value, out pred);

    /// <summary>The lanes that take part and whose value has the same bits as the caller's, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_any_sync")]
    public static uint __match_any_sync(uint mask, float value) =>
        MatchAny<float>(mask, BitConverter.SingleToUInt32Bits(value));

    /// <summary>The lanes that take part, one bit each, if all their values have the same bits, else 0.</summary>
    /// <remarks>
    /// <para>pred becomes 1 if all values have the same bits, else 0.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_all_sync")]
    public static uint __match_all_sync(uint mask, float value, out int pred) =>
        MatchAll<float>(mask, BitConverter.SingleToUInt32Bits(value), out pred);

    /// <summary>The lanes that take part and whose value has the same bits as the caller's, one bit each.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_any_sync")]
    public static uint __match_any_sync(uint mask, double value) =>
        MatchAny<double>(mask, BitConverter.DoubleToUInt64Bits(value));

    /// <summary>The lanes that take part, one bit each, if all their values have the same bits, else 0.</summary>
    /// <remarks>
    /// <para>pred becomes 1 if all values have the same bits, else 0.</para>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Match Functions"; PTX ISA, match.sync.</para>
    /// </remarks>
    [CudaName("__match_all_sync")]
    public static uint __match_all_sync(uint mask, double value, out int pred) =>
        MatchAll<double>(mask, BitConverter.DoubleToUInt64Bits(value), out pred);

    /// <summary>The sum of the values of the lanes that take part. It wraps on overflow.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_add_sync")]
    public static int __reduce_add_sync(uint mask, int value) =>
        Reduce("__reduce_add_sync", mask, value, static (a, b) => unchecked(a + b));

    /// <summary>The smallest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_min_sync")]
    public static int __reduce_min_sync(uint mask, int value) =>
        Reduce("__reduce_min_sync", mask, value, static (a, b) => Math.Min(a, b));

    /// <summary>The largest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_max_sync")]
    public static int __reduce_max_sync(uint mask, int value) =>
        Reduce("__reduce_max_sync", mask, value, static (a, b) => Math.Max(a, b));

    /// <summary>The sum of the values of the lanes that take part. It wraps on overflow.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_add_sync")]
    public static uint __reduce_add_sync(uint mask, uint value) =>
        Reduce("__reduce_add_sync", mask, value, static (a, b) => unchecked(a + b));

    /// <summary>The smallest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_min_sync")]
    public static uint __reduce_min_sync(uint mask, uint value) =>
        Reduce("__reduce_min_sync", mask, value, static (a, b) => Math.Min(a, b));

    /// <summary>The largest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_max_sync")]
    public static uint __reduce_max_sync(uint mask, uint value) =>
        Reduce("__reduce_max_sync", mask, value, static (a, b) => Math.Max(a, b));

    /// <summary>The sum of the values of the lanes that take part. It wraps on overflow.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_add_sync")]
    public static long __reduce_add_sync(uint mask, long value) =>
        Reduce("__reduce_add_sync", mask, value, static (a, b) => unchecked(a + b));

    /// <summary>The smallest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_min_sync")]
    public static long __reduce_min_sync(uint mask, long value) =>
        Reduce("__reduce_min_sync", mask, value, static (a, b) => Math.Min(a, b));

    /// <summary>The largest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_max_sync")]
    public static long __reduce_max_sync(uint mask, long value) =>
        Reduce("__reduce_max_sync", mask, value, static (a, b) => Math.Max(a, b));

    /// <summary>The sum of the values of the lanes that take part. It wraps on overflow.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_add_sync")]
    public static ulong __reduce_add_sync(uint mask, ulong value) =>
        Reduce("__reduce_add_sync", mask, value, static (a, b) => unchecked(a + b));

    /// <summary>The smallest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_min_sync")]
    public static ulong __reduce_min_sync(uint mask, ulong value) =>
        Reduce("__reduce_min_sync", mask, value, static (a, b) => Math.Min(a, b));

    /// <summary>The largest of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_max_sync")]
    public static ulong __reduce_max_sync(uint mask, ulong value) =>
        Reduce("__reduce_max_sync", mask, value, static (a, b) => Math.Max(a, b));

    /// <summary>The bitwise AND of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_and_sync")]
    public static uint __reduce_and_sync(uint mask, uint value) =>
        Reduce("__reduce_and_sync", mask, value, static (a, b) => a & b);

    /// <summary>The bitwise OR of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_or_sync")]
    public static uint __reduce_or_sync(uint mask, uint value) =>
        Reduce("__reduce_or_sync", mask, value, static (a, b) => a | b);

    /// <summary>The bitwise XOR of the values of the lanes that take part.</summary>
    /// <remarks>
    /// <para>The mask has to name the calling lane, else it throws <see cref="InvalidOperationException"/>. Lanes
    /// whose calls differ in name, type or mask don't meet; CUDA leaves that undefined, and here it ends as a
    /// deadlock that launch throws, or, if the lanes waited for exit, goes on without them.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Warp Reduce Functions"; PTX ISA, redux.sync.</para>
    /// </remarks>
    [CudaName("__reduce_xor_sync")]
    public static uint __reduce_xor_sync(uint mask, uint value) =>
        Reduce("__reduce_xor_sync", mask, value, static (a, b) => a ^ b);

    private static (uint Lanes, uint Ballot) Vote(string call, uint mask, int predicate)
    {
        var thread = CudaThread.Current;
        var exchange = thread.Block.MeetWarp(thread, call, mask, predicate != 0);
        var ballot = 0u;
        foreach (var lane in Lanes(exchange.Lanes))
        {
            ballot |= exchange.Values[lane] ? 1u << lane : 0;
        }

        return (exchange.Lanes, ballot);
    }

    // The source lane as the PTX ISA computes it for shfl.sync: a lane outside the range leaves the own value.
    private static T Shuffle<T>(Shfl mode, uint mask, T value, int operand, int width)
        where T : unmanaged, IBinaryNumber<T> =>
        Shuffle(mode, mask, value, operand, width, typeof(T).Name);

    private static T Shuffle<T>(Shfl mode, uint mask, T value, int operand, int width, string typeName)
        where T : unmanaged, IBinaryNumber<T>
    {
        var call = mode switch
        {
            Shfl.Index => "__shfl_sync",
            Shfl.Up => "__shfl_up_sync",
            Shfl.Down => "__shfl_down_sync",
            _ => "__shfl_xor_sync",
        };
        if (width > ThreadBlock.WarpSize || !BitOperations.IsPow2(width))
        {
            throw new InvalidOperationException($"{call}: width {width} isn't 1, 2, 4, 8, 16 or 32.");
        }

        var thread = CudaThread.Current;
        var lane = thread.Lane;
        var offset = operand & (ThreadBlock.WarpSize - 1);
        var first = lane & -width;
        var last = first + width - 1;
        var source = mode switch
        {
            Shfl.Index => first | (offset & (width - 1)),
            Shfl.Up => lane - offset >= first ? lane - offset : lane,
            Shfl.Down => lane + offset <= last ? lane + offset : lane,
            _ => (lane ^ offset) <= last ? lane ^ offset : lane,
        };

        var exchange = thread.Block.MeetWarp(thread, $"{call}({typeName})", mask, value);
        // A kernel may make such a read and discard it, so it goes on; a kernel that uses the value shows it.
        return (exchange.Lanes & (1u << source)) != 0 ? exchange.Values[source] : T.AllBitsSet;
    }

    // The lanes bring the bits of their values, so that NaNs and zeros of either sign stay apart.
    private static uint MatchAny<T>(uint mask, ulong bits)
    {
        var thread = CudaThread.Current;
        var exchange = thread.Block.MeetWarp(thread, $"__match_any_sync({typeof(T).Name})", mask, bits);
        var same = 0u;
        foreach (var lane in Lanes(exchange.Lanes))
        {
            same |= exchange.Values[lane] == bits ? 1u << lane : 0;
        }

        return same;
    }

    private static uint MatchAll<T>(uint mask, ulong bits, out int pred)
    {
        var thread = CudaThread.Current;
        var exchange = thread.Block.MeetWarp(thread, $"__match_all_sync({typeof(T).Name})", mask, bits);
        pred = Lanes(exchange.Lanes).All(lane => exchange.Values[lane] == bits) ? 1 : 0;
        return pred != 0 ? exchange.Lanes : 0;
    }

    private static T Reduce<T>(string call, uint mask, T value, Func<T, T, T> combine)
        where T : unmanaged
    {
        var thread = CudaThread.Current;
        var exchange = thread.Block.MeetWarp(thread, $"{call}({typeof(T).Name})", mask, value);
        return Lanes(exchange.Lanes).Select(lane => exchange.Values[lane]).Aggregate(combine);
    }

    private static IEnumerable<int> Lanes(uint lanes)
    {
        for (var left = lanes; left != 0; left &= left - 1)
        {
            yield return BitOperations.TrailingZeroCount(left);
        }
    }

    private enum Shfl
    {
        Index,
        Up,
        Down,
        Xor,
    }
}
