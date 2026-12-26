using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    /// <summary>Returns 1 if the location is in the global memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has a flat address space, so every location outside the launch's shared memory is reported as global. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: exact for shared versus non-shared memory; constant, grid-constant, and local addresses are reported as global.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isGlobal")]
    public static uint __isGlobal<T>(ref T address)
        where T : unmanaged =>
        SharedMemory.Contains(ref CudaThread.Live(ref address)) ? 0U : 1U;

    /// <summary>Returns 1 if the pointer addresses the global memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has a flat address space, so every pointer outside the launch's shared memory is reported as global. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: exact for shared versus non-shared memory; constant, grid-constant, and local addresses are reported as global.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isGlobal")]
    public static unsafe uint __isGlobal(void* address)
    {
        CudaThread.ThrowIfStopped();
        return SharedMemory.Contains(address) ? 0U : 1U;
    }

    /// <summary>Returns 1 if the location is in the shared memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>Inside <c>launch</c>, checks whether the location lies in the block's pinned shared memory allocations; outside <c>launch</c>, returns 0. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isShared")]
    public static uint __isShared<T>(ref T address)
        where T : unmanaged =>
        SharedMemory.Contains(ref CudaThread.Live(ref address)) ? 1U : 0U;

    /// <summary>Returns 1 if the pointer addresses the shared memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>Inside <c>launch</c>, checks whether the pointer lies in the block's pinned shared memory allocations; outside <c>launch</c>, returns 0. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isShared")]
    public static unsafe uint __isShared(void* address)
    {
        CudaThread.ThrowIfStopped();
        return SharedMemory.Contains(address) ? 1U : 0U;
    }

    /// <summary>Returns 1 if the location is in the constant memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has no separate constant memory space, so this always returns 0 without reading the location. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: always 0 (no separate constant memory space on the processor).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isConstant")]
    public static unsafe uint __isConstant<T>(ref T address)
        where T : unmanaged
    {
        _ = Unsafe.AsPointer(ref CudaThread.Live(ref address));
        return 0U;
    }

    /// <summary>Returns 1 if the pointer addresses the constant memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has no separate constant memory space, so this always returns 0 without dereferencing the pointer. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: always 0 (no separate constant memory space on the processor).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isConstant")]
    public static unsafe uint __isConstant(void* address)
    {
        _ = address;
        CudaThread.ThrowIfStopped();
        return 0U;
    }

    /// <summary>Returns 1 if the location is a kernel parameter annotated with <c>__grid_constant__</c>, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has no separate grid-constant memory space, so this always returns 0 without reading the location. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: always 0 (no separate grid-constant memory space on the processor).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isGridConstant")]
    public static unsafe uint __isGridConstant<T>(ref T address)
        where T : unmanaged
    {
        _ = Unsafe.AsPointer(ref CudaThread.Live(ref address));
        return 0U;
    }

    /// <summary>Returns 1 if the pointer addresses a kernel parameter annotated with <c>__grid_constant__</c>, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has no separate grid-constant memory space, so this always returns 0 without dereferencing the pointer. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: always 0 (no separate grid-constant memory space on the processor).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isGridConstant")]
    public static unsafe uint __isGridConstant(void* address)
    {
        _ = address;
        CudaThread.ThrowIfStopped();
        return 0U;
    }

    /// <summary>Returns 1 if the location is in the local memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has no separate local memory space, so this always returns 0 without reading the location. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: always 0 (no separate local memory space on the processor).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isLocal")]
    public static unsafe uint __isLocal<T>(ref T address)
        where T : unmanaged
    {
        _ = Unsafe.AsPointer(ref CudaThread.Live(ref address));
        return 0U;
    }

    /// <summary>Returns 1 if the pointer addresses the local memory space, or 0 otherwise.</summary>
    /// <remarks>
    /// <para>The processor has no separate local memory space, so this always returns 0 without dereferencing the pointer. In CUDA, behavior is unspecified if the argument is a null pointer.</para>
    /// <para>Result: always 0 (no separate local memory space on the processor).</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Predicate Functions".</para>
    /// </remarks>
    [CudaName("__isLocal")]
    public static unsafe uint __isLocal(void* address)
    {
        _ = address;
        CudaThread.ThrowIfStopped();
        return 0U;
    }

    /// <summary>Converts a generic pointer to a global-space address representation.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit special address spaces, truncating the result to 32 bits does not preserve the address on 64-bit hosts.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_generic_to_global")]
    public static unsafe nuint __cvta_generic_to_global(void* address) => (nuint)address;

    /// <summary>Converts a generic pointer to a shared-space address representation.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit shared address space, truncating the result to 32 bits does not preserve the address on 64-bit hosts.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_generic_to_shared")]
    public static unsafe nuint __cvta_generic_to_shared(void* address) => (nuint)address;

    /// <summary>Converts a generic pointer to a constant-space address representation.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit constant address space, truncating the result to 32 bits does not preserve the address on 64-bit hosts.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_generic_to_constant")]
    public static unsafe nuint __cvta_generic_to_constant(void* address) => (nuint)address;

    /// <summary>Converts a generic pointer to a local-space address representation.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit local address space, truncating the result to 32 bits does not preserve the address on 64-bit hosts.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_generic_to_local")]
    public static unsafe nuint __cvta_generic_to_local(void* address) => (nuint)address;

    /// <summary>Converts a global-space address representation back to a generic pointer.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit special address spaces, zero-extending a truncated 32-bit value does not recover a 64-bit host address.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_global_to_generic")]
    public static unsafe void* __cvta_global_to_generic(nuint raw_ptr) => (void*)raw_ptr;

    /// <summary>Converts a shared-space address representation back to a generic pointer.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit shared address space, zero-extending a truncated 32-bit value does not recover a 64-bit host address.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_shared_to_generic")]
    public static unsafe void* __cvta_shared_to_generic(nuint raw_ptr) => (void*)raw_ptr;

    /// <summary>Converts a constant-space address representation back to a generic pointer.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit constant address space, zero-extending a truncated 32-bit value does not recover a 64-bit host address.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_constant_to_generic")]
    public static unsafe void* __cvta_constant_to_generic(nuint raw_ptr) => (void*)raw_ptr;

    /// <summary>Converts a local-space address representation back to a generic pointer.</summary>
    /// <remarks>
    /// <para>The processor has a flat virtual address space, so this returns the address bits unchanged and round-trips exactly. Unlike CUDA's smaller-than-32-bit local address space, zero-extending a truncated 32-bit value does not recover a 64-bit host address.</para>
    /// <para>Result: exact round-trip in a flat virtual address space.</para>
    /// <para>Source: CUDA C++ Programming Guide, "Address Space Conversion Functions".</para>
    /// </remarks>
    [CudaName("__cvta_local_to_generic")]
    public static unsafe void* __cvta_local_to_generic(nuint raw_ptr) => (void*)raw_ptr;
}
