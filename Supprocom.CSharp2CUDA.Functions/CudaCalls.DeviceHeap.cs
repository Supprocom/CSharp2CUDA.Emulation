using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>
    /// Gets or sets the size limit in bytes of the process-wide device heap (default 8388608 bytes).
    /// Setting this property discards the current heap immediately, invalidating all live heap pointers;
    /// the next allocation reserves a new native block of the configured size.
    /// </summary>
    /// <remarks>
    /// <para>Result: host configuration property matching CUDA's device heap limit setting.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations".</para>
    /// </remarks>
    public static long deviceHeapBytes
    {
        get => DeviceHeap.LimitBytes;
        set => DeviceHeap.LimitBytes = value;
    }

    /// <summary>Allocates at least <paramref name="size"/> bytes from the process-wide device heap.</summary>
    /// <remarks>
    /// <para>
    /// Returns a 16-byte-aligned pointer into the shared native heap, or <see langword="null"/> if insufficient
    /// free space remains. Allocated memory is uninitialized and persists across threads, blocks, and launches
    /// until freed. Each allocation counts its size rounded up to a multiple of 16 bytes against
    /// <see cref="deviceHeapBytes"/>; a zero-byte request reserves 16 bytes and returns a unique freeable pointer.
    /// </para>
    /// <para>Result: exact alignment and limit semantics; CUDA does not specify allocator bookkeeping overhead or zero-size uniqueness.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations".</para>
    /// </remarks>
    [CudaName("malloc")]
    public static unsafe void* malloc(nuint size)
    {
        CudaThread.ThrowIfStopped();
        return (void*)DeviceHeap.Allocate(size, 16);
    }

    /// <summary>Frees a pointer previously returned by a device heap allocation.</summary>
    /// <remarks>
    /// <para>
    /// Passing <see langword="null"/> has no effect. Passing a pointer that was not returned by the current device
    /// heap or was already freed throws <see cref="InvalidOperationException"/> (undefined behavior in CUDA).
    /// </para>
    /// <para>Result: exact for valid and null pointers; invalid or duplicate frees throw <see cref="InvalidOperationException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations".</para>
    /// </remarks>
    [CudaName("free")]
    public static unsafe void free(void* address)
    {
        CudaThread.ThrowIfStopped();
        DeviceHeap.Free((nuint)address);
    }

    /// <summary>Allocates at least <paramref name="size"/> bytes from the process-wide device heap.</summary>
    /// <remarks>
    /// <para>Behaves identically to <see cref="malloc"/>.</para>
    /// <para>Result: exact alignment and limit semantics; CUDA does not specify allocator bookkeeping overhead.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations"; ISO C++ &lt;cstdlib&gt;.</para>
    /// </remarks>
    [CudaName("cuda::std::malloc")]
    public static unsafe void* cuda_std_malloc(nuint size)
    {
        CudaThread.ThrowIfStopped();
        return (void*)DeviceHeap.Allocate(size, 16);
    }

    /// <summary>Allocates zero-initialized storage for <paramref name="num"/> elements of <paramref name="size"/> bytes each.</summary>
    /// <remarks>
    /// <para>
    /// Returns <see langword="null"/> if <paramref name="num"/> multiplied by <paramref name="size"/> overflows or
    /// if the device heap does not have enough free bytes. Zeroes the allocated bytes before returning.
    /// </para>
    /// <para>Result: exact zero-initialization and overflow handling; CUDA does not specify allocator bookkeeping overhead.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations"; ISO C11 &lt;stdlib.h&gt;.</para>
    /// </remarks>
    [CudaName("cuda::std::calloc")]
    public static unsafe void* cuda_std_calloc(nuint num, nuint size)
    {
        CudaThread.ThrowIfStopped();
        return (void*)DeviceHeap.Calloc(num, size);
    }

    /// <summary>Allocates at least <paramref name="size"/> bytes aligned to <paramref name="align"/> bytes from the device heap.</summary>
    /// <remarks>
    /// <para>
    /// Returns <see langword="null"/> when <paramref name="align"/> is zero or not a power of two, or when free
    /// space does not suffice. Effective alignment is at least 16 bytes.
    /// </para>
    /// <para>Result: exact alignment and limit semantics; CUDA does not specify allocator bookkeeping overhead.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations"; ISO C11 &lt;stdlib.h&gt;.</para>
    /// </remarks>
    [CudaName("cuda::std::aligned_alloc")]
    public static unsafe void* cuda_std_aligned_alloc(nuint align, nuint size)
    {
        CudaThread.ThrowIfStopped();
        return (void*)DeviceHeap.Allocate(size, align);
    }

    /// <summary>Frees a pointer previously returned by a device heap allocation.</summary>
    /// <remarks>
    /// <para>Behaves identically to <see cref="free"/>.</para>
    /// <para>Result: exact for valid and null pointers; invalid or duplicate frees throw <see cref="InvalidOperationException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations"; ISO C++ &lt;cstdlib&gt;.</para>
    /// </remarks>
    [CudaName("cuda::std::free")]
    public static unsafe void cuda_std_free(void* address)
    {
        CudaThread.ThrowIfStopped();
        DeviceHeap.Free((nuint)address);
    }

    /// <summary>Allocates at least <paramref name="size"/> bytes aligned to <paramref name="align"/> bytes from the device heap.</summary>
    /// <remarks>
    /// <para>
    /// Returns <see langword="null"/> when <paramref name="align"/> is zero or not a power of two, or when free
    /// space does not suffice. Effective alignment is at least 16 bytes.
    /// </para>
    /// <para>Result: exact alignment and limit semantics; CUDA does not specify allocator bookkeeping overhead.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations".</para>
    /// </remarks>
    [CudaName("__nv_aligned_device_malloc")]
    public static unsafe void* __nv_aligned_device_malloc(nuint size, nuint align)
    {
        CudaThread.ThrowIfStopped();
        return (void*)DeviceHeap.Allocate(size, align);
    }

    /// <summary>Copies <paramref name="size"/> bytes from <paramref name="src"/> to <paramref name="dest"/> and returns <paramref name="dest"/>.</summary>
    /// <remarks>
    /// <para>In CUDA, behavior is undefined for overlapping buffers; this copy uses <see cref="NativeMemory.Copy"/>.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations"; ISO C11 &lt;string.h&gt;.</para>
    /// </remarks>
    [CudaName("memcpy")]
    public static unsafe void* memcpy(void* dest, void* src, nuint size)
    {
        CudaThread.ThrowIfStopped();
        if (size != 0)
        {
            NativeMemory.Copy(src, dest, size);
        }

        return dest;
    }

    /// <summary>Fills <paramref name="size"/> bytes starting at <paramref name="address"/> with <paramref name="value"/> converted to <see cref="byte"/>.</summary>
    /// <remarks>
    /// <para>Returns <paramref name="address"/> unchanged.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations"; ISO C11 &lt;string.h&gt;.</para>
    /// </remarks>
    [CudaName("memset")]
    public static unsafe void* memset(void* address, int value, nuint size)
    {
        CudaThread.ThrowIfStopped();
        if (size != 0)
        {
            NativeMemory.Fill(address, size, unchecked((byte)value));
        }

        return address;
    }

    /// <summary>Allocates thread-local 16-byte-aligned native memory that does not count against the device heap limit.</summary>
    /// <remarks>
    /// <para>
    /// CUDA frees <c>alloca</c> storage when the calling function returns. Because a C# method cannot observe
    /// arbitrary caller frames, this library releases each thread's allocations when its kernel invocation ends.
    /// Each call returns a distinct 16-byte-aligned block.
    /// </para>
    /// <para>Result: exact alignment and per-thread lifetime within a kernel call; released at kernel exit rather than inner function exit.</para>
    /// <para>Source: CUDA C++ Programming Guide, "alloca()".</para>
    /// </remarks>
    [CudaName("alloca")]
    public static unsafe void* alloca(nuint size)
    {
        CudaThread.ThrowIfStopped();
        return (void*)DeviceHeap.Alloca(size);
    }

    /// <summary>Allocates an array of <paramref name="n"/> elements of <typeparamref name="T"/> from the device heap.</summary>
    /// <remarks>
    /// <para>
    /// Allocates <c>n * sizeof(T)</c> bytes using the process-wide device heap and returns a <see cref="Span{T}"/>
    /// over the uninitialized storage. Throws <see cref="ArgumentOutOfRangeException"/> if <paramref name="n"/> is
    /// negative and <see cref="InvalidOperationException"/> if the byte count overflows or free heap space does not suffice.
    /// A zero-length request allocates a unique 16-byte heap slot so <see cref="delete_array{T}"/> can free it.
    /// </para>
    /// <para>Result: exact heap-backed array allocation; throws <see cref="InvalidOperationException"/> on exhaustion because <see cref="Span{T}"/> has no null value.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations" and C++ Language Support.</para>
    /// </remarks>
    [CudaName("new")]
    public static unsafe Span<T> new_array<T>(int n)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        ArgumentOutOfRangeException.ThrowIfNegative(n);
        var elementSize = (nuint)Unsafe.SizeOf<T>();
        var count = (nuint)n;
        if (count != 0 && elementSize > nuint.MaxValue / count)
        {
            throw new InvalidOperationException("The requested device array size overflows.");
        }

        var address = DeviceHeap.Allocate(count * elementSize, 16);
        if (address == 0)
        {
            throw new InvalidOperationException("The device heap does not have enough free bytes.");
        }

        ref var first = ref AtomicBits.As<byte, T>(ref *(byte*)address);
        return MemoryMarshal.CreateSpan(ref first, n);
    }

    /// <summary>Frees an array previously allocated by <see cref="new_array{T}"/>.</summary>
    /// <remarks>
    /// <para>
    /// Passing <see cref="Span{T}.Empty"/> (a null backing reference) has no effect. Passing a span not backed by a
    /// live device heap allocation throws <see cref="InvalidOperationException"/>.
    /// </para>
    /// <para>Result: exact for valid and empty spans; invalid or duplicate frees throw <see cref="InvalidOperationException"/>.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Dynamic Global Memory Allocation and Operations" and C++ Language Support.</para>
    /// </remarks>
    [CudaName("delete[]")]
    public static unsafe void delete_array<T>(Span<T> block)
        where T : unmanaged
    {
        CudaThread.ThrowIfStopped();
        if (block.IsEmpty)
        {
            DeviceHeap.Free((nuint)Unsafe.AsPointer(ref MemoryMarshal.GetReference(block)));
            return;
        }

        fixed (T* address = block)
        {
            DeviceHeap.Free((nuint)address);
        }
    }
}
