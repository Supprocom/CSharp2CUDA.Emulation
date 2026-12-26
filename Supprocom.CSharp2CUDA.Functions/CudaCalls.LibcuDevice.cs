using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    // UGG override: UGG7001
    // Why: PTX shuffle width must be at least 1 lane per segment.
    private const int MinShuffleWidth = 1;

    /// <summary>Returns a 32-bit mask with bits set for every lane strictly below the calling thread's lane index.</summary>
    /// <remarks>
    /// <para>Requires a running thread inside <c>launch</c>; throws <see cref="InvalidOperationException"/> otherwise.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: PTX ISA 9.5, Special Registers (<c>%lanemask_lt</c>).</para>
    /// </remarks>
    [CudaName("__lanemask_lt")]
    public static uint __lanemask_lt() => (1u << CudaThread.Current.Lane) - 1u;

    /// <summary>Reports whether <paramref name="address"/> belongs to the specified device address space.</summary>
    /// <remarks>
    /// <para>Reuses <c>__isGlobal</c>, <c>__isShared</c>, <c>__isConstant</c>, <c>__isLocal</c>, and <c>__isGridConstant</c>; <c>cluster_shared</c> uses <c>__isShared</c> because a block's own shared memory lies in the cluster shared window on <c>sm_90</c>.</para>
    /// <para>Result: agrees with the existing address-space predicate intrinsics for the same pointer.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::is_address_from</c>); CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("cuda::device::is_address_from")]
    public static unsafe bool is_address_from(void* address, cuda_device_address_space space) =>
        space switch
        {
            cuda_device_address_space.global => __isGlobal(address) != 0u,
            cuda_device_address_space.shared => __isShared(address) != 0u,
            cuda_device_address_space.constant => __isConstant(address) != 0u,
            cuda_device_address_space.local => __isLocal(address) != 0u,
            cuda_device_address_space.grid_constant => __isGridConstant(address) != 0u,
            cuda_device_address_space.cluster_shared => __isShared(address) != 0u,
            _ => throw new ArgumentOutOfRangeException(nameof(space), space, "Unknown CUDA device address space."),
        };

    /// <summary>Reports whether <paramref name="obj"/> resides in the specified device address space.</summary>
    /// <remarks>
    /// <para>Reuses <c>__isGlobal</c>, <c>__isShared</c>, <c>__isConstant</c>, <c>__isLocal</c>, and <c>__isGridConstant</c>; <c>cluster_shared</c> uses <c>__isShared</c> because a block's own shared memory lies in the cluster shared window on <c>sm_90</c>.</para>
    /// <para>Result: agrees with the existing address-space predicate intrinsics for the same object.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::is_object_from</c>); CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("cuda::device::is_object_from")]
    public static bool is_object_from<T>(ref T obj, cuda_device_address_space space)
        where T : unmanaged =>
        space switch
        {
            cuda_device_address_space.global => __isGlobal(ref obj) != 0u,
            cuda_device_address_space.shared => __isShared(ref obj) != 0u,
            cuda_device_address_space.constant => __isConstant(ref obj) != 0u,
            cuda_device_address_space.local => __isLocal(ref obj) != 0u,
            cuda_device_address_space.grid_constant => __isGridConstant(ref obj) != 0u,
            cuda_device_address_space.cluster_shared => __isShared(ref obj) != 0u,
            _ => throw new ArgumentOutOfRangeException(nameof(space), space, "Unknown CUDA device address space."),
        };

    /// <summary>Reads <paramref name="data"/> from lane <paramref name="src_lane"/> modulo <paramref name="width"/> within the caller's window.</summary>
    /// <remarks>
    /// <para>Supports any unmanaged <typeparamref name="T"/> of arbitrary size. Mandates power-of-2 <paramref name="width"/> in [1, 32], non-zero <paramref name="lane_mask"/>, and both caller and source lanes inside <paramref name="lane_mask"/>. Always returns <c>pred = true</c>.</para>
    /// <para>Result: exact (all value bytes preserved; all bits set if a participating lane exited early).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle_idx</c>); PTX ISA 9.5, <c>shfl.sync.idx</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_shuffle_idx")]
    public static warp_shuffle_result<T> warp_shuffle_idx<T>(
        T data,
        int src_lane,
        uint lane_mask = uint.MaxValue,
        [CudaTemplateArgument] int width = ThreadBlock.WarpSize)
        where T : unmanaged
    {
        const string call = "cuda::device::warp_shuffle_idx";
        ValidateShuffleWidth(call, width);
        return ShuffleResult(ShuffleKind.Index, call, data, src_lane, lane_mask, width);
    }

    /// <summary>Reads <paramref name="data"/> from the lane <paramref name="delta"/> below the caller, keeping the caller's value if that leaves the window.</summary>
    /// <remarks>
    /// <para>Supports any unmanaged <typeparamref name="T"/> of arbitrary size. Mandates power-of-2 <paramref name="width"/> in [1, 32], <paramref name="delta"/> in [0, <paramref name="width"/>), non-zero <paramref name="lane_mask"/>, and both caller and source lanes inside <paramref name="lane_mask"/>. Sets <c>pred</c> to <see langword="true"/> only when the source lane stays inside the window.</para>
    /// <para>Result: exact (all value bytes preserved; caller's value retained when <c>pred</c> is <see langword="false"/>).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle_up</c>); PTX ISA 9.5, <c>shfl.sync.up</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_shuffle_up")]
    public static warp_shuffle_result<T> warp_shuffle_up<T>(
        T data,
        int delta,
        uint lane_mask = uint.MaxValue,
        [CudaTemplateArgument] int width = ThreadBlock.WarpSize)
        where T : unmanaged
    {
        const string call = "cuda::device::warp_shuffle_up";
        ValidateShuffleWidth(call, width);
        if (delta < 0 || delta >= width)
        {
            throw new ArgumentOutOfRangeException(nameof(delta), delta, $"{call}: delta must be in [0, {width}).");
        }

        return ShuffleResult(ShuffleKind.Up, call, data, delta, lane_mask, width);
    }

    /// <summary>Reads <paramref name="data"/> from the lane <paramref name="delta"/> above the caller, keeping the caller's value if that leaves the window.</summary>
    /// <remarks>
    /// <para>Supports any unmanaged <typeparamref name="T"/> of arbitrary size. Mandates power-of-2 <paramref name="width"/> in [1, 32], <paramref name="delta"/> in [0, <paramref name="width"/>), non-zero <paramref name="lane_mask"/>, and both caller and source lanes inside <paramref name="lane_mask"/>. Sets <c>pred</c> to <see langword="true"/> only when the source lane stays inside the window.</para>
    /// <para>Result: exact (all value bytes preserved; caller's value retained when <c>pred</c> is <see langword="false"/>).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle_down</c>); PTX ISA 9.5, <c>shfl.sync.down</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_shuffle_down")]
    public static warp_shuffle_result<T> warp_shuffle_down<T>(
        T data,
        int delta,
        uint lane_mask = uint.MaxValue,
        [CudaTemplateArgument] int width = ThreadBlock.WarpSize)
        where T : unmanaged
    {
        const string call = "cuda::device::warp_shuffle_down";
        ValidateShuffleWidth(call, width);
        if (delta < 0 || delta >= width)
        {
            throw new ArgumentOutOfRangeException(nameof(delta), delta, $"{call}: delta must be in [0, {width}).");
        }

        return ShuffleResult(ShuffleKind.Down, call, data, delta, lane_mask, width);
    }

    /// <summary>Reads <paramref name="data"/> from the lane whose index equals the caller's lane XOR <paramref name="xor_mask"/>.</summary>
    /// <remarks>
    /// <para>Supports any unmanaged <typeparamref name="T"/> of arbitrary size. Mandates power-of-2 <paramref name="width"/> in [1, 32], <paramref name="xor_mask"/> in [1, <paramref name="width"/>) (or 0 when <paramref name="width"/> is 1), non-zero <paramref name="lane_mask"/>, and both caller and source lanes inside <paramref name="lane_mask"/>. Always returns <c>pred = true</c>.</para>
    /// <para>Result: exact (all value bytes preserved; all bits set if a participating lane exited early).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle_xor</c>); PTX ISA 9.5, <c>shfl.sync.bfly</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_shuffle_xor")]
    public static warp_shuffle_result<T> warp_shuffle_xor<T>(
        T data,
        int xor_mask,
        uint lane_mask = uint.MaxValue,
        [CudaTemplateArgument] int width = ThreadBlock.WarpSize)
        where T : unmanaged
    {
        const string call = "cuda::device::warp_shuffle_xor";
        ValidateShuffleWidth(call, width);
        var minXor = width == MinShuffleWidth ? 0 : MinShuffleWidth;
        if (xor_mask < minXor || xor_mask >= width)
        {
            throw new ArgumentOutOfRangeException(
                nameof(xor_mask),
                xor_mask,
                $"{call}: xor_mask must be in [{minXor}, {width}).");
        }

        return ShuffleResult(ShuffleKind.Xor, call, data, xor_mask, lane_mask, width);
    }

    /// <summary>Reports whether every participating lane in the warp holds the same bitwise value.</summary>
    /// <remarks>
    /// <para>Uses a lane mask of all 32 lanes (<c>0xFFFFFFFF</c>). For <see cref="bool"/>, evaluates participation with <c>__ballot_sync</c> semantics; for all other unmanaged types, compares every value byte using <c>__match_all_sync</c>.</para>
    /// <para>Result: exact bitwise equality across all participating lanes.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>); PTX ISA 9.5, <c>match.sync</c> and <c>vote.sync</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_match_all")]
    public static bool warp_match_all<T>(in T value)
        where T : unmanaged =>
        warp_match_all(in value, uint.MaxValue);

    /// <summary>Reports whether every participating lane in <paramref name="lane_mask"/> holds the same bitwise value.</summary>
    /// <remarks>
    /// <para>Throws <see cref="InvalidOperationException"/> if <paramref name="lane_mask"/> is 0 or omits the calling lane. For <see cref="bool"/>, evaluates participation with <c>__ballot_sync</c> semantics; for all other unmanaged types, compares every value byte using <c>__match_all_sync</c>.</para>
    /// <para>Result: exact bitwise equality across all participating lanes.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>); PTX ISA 9.5, <c>match.sync</c> and <c>vote.sync</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_match_all")]
    public static bool warp_match_all<T>(in T value, uint lane_mask)
        where T : unmanaged
    {
        if (lane_mask == 0u)
        {
            throw new InvalidOperationException("cuda::device::warp_match_all: lane_mask cannot be 0.");
        }

        return typeof(T) == typeof(bool)
            ? MatchAllBool(lane_mask, Unsafe.BitCast<T, bool>(value))
            : MatchAllBytes(in value, lane_mask);
    }

    /// <summary>Reports whether every participating lane in <paramref name="mask"/> holds the same bitwise value.</summary>
    /// <remarks>
    /// <para>Overload accepting <see cref="lane_mask"/> directly. Throws <see cref="InvalidOperationException"/> if <paramref name="mask"/> is 0 or omits the calling lane.</para>
    /// <para>Result: exact bitwise equality across all participating lanes.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>); PTX ISA 9.5, <c>match.sync</c> and <c>vote.sync</c>.</para>
    /// </remarks>
    [CudaName("cuda::device::warp_match_all")]
    public static bool warp_match_all<T>(in T value, lane_mask mask)
        where T : unmanaged =>
        warp_match_all(in value, (uint)mask);

    /// <summary>Establishes memory ordering according to <paramref name="order"/> with system scope.</summary>
    /// <remarks>
    /// <para>Result: exact (non-relaxed orders emit a full memory barrier on the processor).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::atomic_thread_fence</c>); CUDA C++ Programming Guide, "Built-in Atomic Functions".</para>
    /// </remarks>
    [CudaName("cuda::atomic_thread_fence")]
    public static void atomic_thread_fence(cuda_memory_order order) =>
        atomic_thread_fence(order, cuda_thread_scope.thread_scope_system);

    /// <summary>Establishes memory ordering according to <paramref name="order"/> and <paramref name="scope"/>.</summary>
    /// <remarks>
    /// <para>Maps <see cref="cuda_memory_order"/> and <see cref="cuda_thread_scope"/> to the built-in atomic constants and delegates to <c>__nv_atomic_thread_fence</c>.</para>
    /// <para>Result: exact (non-relaxed orders emit a full memory barrier on the processor regardless of scope).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::atomic_thread_fence</c>); CUDA C++ Programming Guide, "Built-in Atomic Functions".</para>
    /// </remarks>
    [CudaName("cuda::atomic_thread_fence")]
    public static void atomic_thread_fence(cuda_memory_order order, cuda_thread_scope scope) =>
        __nv_atomic_thread_fence(ToNativeOrder(order), ToNativeScope(scope));

    /// <summary>Terminates execution immediately by invoking <c>__trap</c>.</summary>
    /// <remarks>
    /// <para>Result: exact; aborts the running kernel or throws <see cref="InvalidOperationException"/> outside <c>launch</c>.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::std::terminate</c>); CUDA C++ Programming Guide, "Trap Function".</para>
    /// </remarks>
    [DoesNotReturn]
    [CudaName("cuda::std::terminate")]
    public static void terminate() => __trap();

    /// <summary>Returns <paramref name="address"/> unchanged while hinting that it is aligned to at least <paramref name="alignment"/> bytes.</summary>
    /// <remarks>
    /// <para>The alignment hint is a no-op on the processor and returns the pointer unchanged without inspecting alignment.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::std::assume_aligned</c>); C++20 standard, [ptr.align].</para>
    /// </remarks>
    [CudaName("cuda::std::assume_aligned")]
    public static unsafe T* assume_aligned<T>([CudaTemplateArgument] nuint alignment, T* address)
        where T : unmanaged
    {
        _ = alignment;
        return address;
    }

    /// <summary>Returns <paramref name="address"/> unchanged while hinting that it is aligned to at least <paramref name="alignment"/> bytes.</summary>
    /// <remarks>
    /// <para>The alignment hint is a no-op on the processor and returns the reference unchanged without inspecting alignment.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::std::assume_aligned</c>); C++20 standard, [ptr.align].</para>
    /// </remarks>
    [CudaName("cuda::std::assume_aligned")]
    public static ref T assume_aligned<T>([CudaTemplateArgument] nuint alignment, ref T address)
    {
        _ = alignment;
        return ref address;
    }

    /// <summary>Reinterprets the raw bits of <paramref name="value"/> as <typeparamref name="TTo"/>.</summary>
    /// <remarks>
    /// <para>Delegates to <see cref="Unsafe.BitCast{TFrom, TTo}(TFrom)"/>, which throws <see cref="NotSupportedException"/> if the sizes of <typeparamref name="TFrom"/> and <typeparamref name="TTo"/> differ.</para>
    /// <para>Result: exact (all bits preserved, including NaN payloads and signed zeros).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::std::bit_cast</c>); C++20 standard, [bit.cast].</para>
    /// </remarks>
    [CudaName("cuda::std::bit_cast")]
    public static TTo bit_cast<TTo, TFrom>(TFrom value)
        where TTo : unmanaged
        where TFrom : unmanaged =>
        Unsafe.BitCast<TFrom, TTo>(value);

    /// <summary>Returns the architecture traits for compute capability 9.0 (<c>sm_90</c>).</summary>
    /// <remarks>
    /// <para>Result: exact for compute capability 9.0 (<c>sm_90</c>).</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::current_arch_traits</c>); CUDA C++ Programming Guide, Compute Capabilities (<c>sm_90</c>).</para>
    /// </remarks>
    [CudaName("cuda::device::current_arch_traits")]
    public static arch_traits current_arch_traits() => new();

    private static void ValidateShuffleWidth(string call, int width)
    {
        if (width < MinShuffleWidth || width > ThreadBlock.WarpSize || !BitOperations.IsPow2(width))
        {
            throw new InvalidOperationException($"{call}: width {width} must be a power of 2 in [1, {ThreadBlock.WarpSize}].");
        }
    }

    private static warp_shuffle_result<T> ShuffleResult<T>(
        ShuffleKind mode,
        string call,
        T data,
        int operand,
        uint laneMask,
        int width)
        where T : unmanaged
    {
        if (laneMask == 0u)
        {
            throw new InvalidOperationException($"{call}: lane_mask cannot be 0.");
        }

        var thread = CudaThread.Current;
        var lane = thread.Lane;
        var first = lane & -width;
        var last = first + width - 1;
        var (source, pred) = mode switch
        {
            ShuffleKind.Index => (first | (operand & (width - 1)), true),
            ShuffleKind.Xor => (lane ^ operand, true),
            ShuffleKind.Up => lane - operand >= first ? (lane - operand, true) : (lane, false),
            _ => lane + operand <= last ? (lane + operand, true) : (lane, false),
        };

        if ((laneMask & (1u << lane)) == 0u)
        {
            throw new InvalidOperationException($"{call}: lane {lane} calls with lane_mask 0x{laneMask:X8}, which doesn't name it.");
        }

        if ((laneMask & (1u << source)) == 0u)
        {
            throw new InvalidOperationException($"{call}: source lane {source} is not in lane_mask 0x{laneMask:X8}.");
        }

        var exchange = thread.Block.MeetWarp(thread, $"{call}({typeof(T).Name})", laneMask, data);
        var result = data;
        if (pred)
        {
            result = (exchange.Lanes & (1u << source)) != 0u ? exchange.Values[source] : AllBitsSetValue<T>();
        }

        return new warp_shuffle_result<T> { data = result, pred = pred };
    }

    private static T AllBitsSetValue<T>()
        where T : unmanaged
    {
        T value = default;
        MemoryMarshal.AsBytes(MemoryMarshal.CreateSpan(ref value, 1)).Fill(byte.MaxValue);
        return value;
    }

    private static bool MatchAllBool(uint laneMask, bool flag)
    {
        var thread = CudaThread.Current;
        var exchange = thread.Block.MeetWarp(thread, "__ballot_sync", laneMask, flag);
        var ballot = 0u;
        for (var left = exchange.Lanes; left != 0u; left &= left - 1u)
        {
            var lane = BitOperations.TrailingZeroCount(left);
            if (exchange.Values[lane])
            {
                ballot |= 1u << lane;
            }
        }

        return ballot == 0u || ballot == exchange.Lanes;
    }

    private static bool MatchAllBytes<T>(in T value, uint laneMask)
        where T : unmanaged
    {
        var bytes = MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value));
        if (bytes.Length == sizeof(uint))
        {
            _ = __match_all_sync(laneMask, ReadUInt32LE(bytes), out var pred);
            return pred != 0;
        }

        if (bytes.Length == sizeof(ulong))
        {
            _ = __match_all_sync(laneMask, ReadUInt64LE(bytes), out var pred);
            return pred != 0;
        }

        var allMatch = true;
        while (bytes.Length >= sizeof(ulong))
        {
            _ = __match_all_sync(laneMask, ReadUInt64LE(bytes), out var pred);
            allMatch &= pred != 0;
            bytes = bytes[sizeof(ulong)..];
        }

        if (bytes.Length >= sizeof(uint))
        {
            _ = __match_all_sync(laneMask, ReadUInt32LE(bytes), out var pred);
            allMatch &= pred != 0;
            bytes = bytes[sizeof(uint)..];
        }

        if (!bytes.IsEmpty)
        {
            Span<byte> tail = stackalloc byte[sizeof(uint)];
            tail.Clear();
            bytes.CopyTo(tail);
            _ = __match_all_sync(laneMask, ReadUInt32LE(tail), out var pred);
            allMatch &= pred != 0;
        }

        return allMatch;
    }

    private static uint ReadUInt32LE(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < sizeof(uint))
        {
            throw new ArgumentException("Span must contain at least 4 bytes.", nameof(bytes));
        }

        return bytes[0] | ((uint)bytes[1] << 8) | ((uint)bytes[2] << 16) | ((uint)bytes[3] << 24);
    }

    private static ulong ReadUInt64LE(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < sizeof(ulong))
        {
            throw new ArgumentException("Span must contain at least 8 bytes.", nameof(bytes));
        }

        return ReadUInt32LE(bytes) | ((ulong)ReadUInt32LE(bytes[sizeof(uint)..]) << 32);
    }

    private static int ToNativeOrder(cuda_memory_order order) =>
        order switch
        {
            cuda_memory_order.memory_order_relaxed => __NV_ATOMIC_RELAXED,
            cuda_memory_order.memory_order_consume => __NV_ATOMIC_CONSUME,
            cuda_memory_order.memory_order_acquire => __NV_ATOMIC_ACQUIRE,
            cuda_memory_order.memory_order_release => __NV_ATOMIC_RELEASE,
            cuda_memory_order.memory_order_acq_rel => __NV_ATOMIC_ACQ_REL,
            cuda_memory_order.memory_order_seq_cst => __NV_ATOMIC_SEQ_CST,
            _ => throw new ArgumentOutOfRangeException(nameof(order), order, "Unknown atomic memory order."),
        };

    private static int ToNativeScope(cuda_thread_scope scope) =>
        scope switch
        {
            cuda_thread_scope.thread_scope_thread => __NV_THREAD_SCOPE_THREAD,
            cuda_thread_scope.thread_scope_block => __NV_THREAD_SCOPE_BLOCK,
            cuda_thread_scope.thread_scope_cluster => __NV_THREAD_SCOPE_CLUSTER,
            cuda_thread_scope.thread_scope_device => __NV_THREAD_SCOPE_DEVICE,
            cuda_thread_scope.thread_scope_system => __NV_THREAD_SCOPE_SYSTEM,
            _ => throw new ArgumentOutOfRangeException(nameof(scope), scope, "Unknown atomic thread scope."),
        };

    private enum ShuffleKind
    {
        Index,
        Up,
        Down,
        Xor,
    }
}
