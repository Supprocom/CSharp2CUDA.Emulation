using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Relaxed atomic memory order.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_ATOMIC_RELAXED")]
    public const int __NV_ATOMIC_RELAXED = 0;

    /// <summary>Consume atomic memory order.</summary>
    /// <remarks>
    /// Result: exact (implemented with at least acquire ordering, matching CUDA).
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_ATOMIC_CONSUME")]
    public const int __NV_ATOMIC_CONSUME = 1;

    /// <summary>Acquire atomic memory order.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_ATOMIC_ACQUIRE")]
    public const int __NV_ATOMIC_ACQUIRE = 2;

    /// <summary>Release atomic memory order.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_ATOMIC_RELEASE")]
    public const int __NV_ATOMIC_RELEASE = 3;

    /// <summary>Acquire-release atomic memory order.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_ATOMIC_ACQ_REL")]
    public const int __NV_ATOMIC_ACQ_REL = 4;

    /// <summary>Sequentially consistent atomic memory order.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_ATOMIC_SEQ_CST")]
    public const int __NV_ATOMIC_SEQ_CST = 5;

    /// <summary>Thread-local scope for atomic built-ins.</summary>
    /// <remarks>
    /// Result: exact (values match CUDA 12.8+ enum order; implemented with wider host-wide ordering).
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_THREAD_SCOPE_THREAD")]
    public const int __NV_THREAD_SCOPE_THREAD = 0;

    /// <summary>Thread-block scope for atomic built-ins.</summary>
    /// <remarks>
    /// Result: exact (values match CUDA 12.8+ enum order; on the processor all scopes use host-wide ordering).
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_THREAD_SCOPE_BLOCK")]
    public const int __NV_THREAD_SCOPE_BLOCK = 1;

    /// <summary>Cluster scope for atomic built-ins.</summary>
    /// <remarks>
    /// Result: exact (values match CUDA 12.8+ enum order; on the processor all scopes use host-wide ordering).
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_THREAD_SCOPE_CLUSTER")]
    public const int __NV_THREAD_SCOPE_CLUSTER = 2;

    /// <summary>Device scope for atomic built-ins.</summary>
    /// <remarks>
    /// Result: exact (values match CUDA 12.8+ enum order; on the processor all scopes use host-wide ordering).
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_THREAD_SCOPE_DEVICE")]
    public const int __NV_THREAD_SCOPE_DEVICE = 3;

    /// <summary>System scope for atomic built-ins.</summary>
    /// <remarks>
    /// Result: exact (values match CUDA 12.8+ enum order; on the processor all scopes use host-wide ordering).
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions" (CUDA 12.8+).
    /// </remarks>
    [CudaName("__NV_THREAD_SCOPE_SYSTEM")]
    public const int __NV_THREAD_SCOPE_SYSTEM = 4;

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static int __nv_atomic_fetch_add(ref int address, int val, int order) =>
        __nv_atomic_fetch_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static int __nv_atomic_fetch_add(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAdd(ref address, val);
    }

    /// <summary>Atomically adds val to the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref int address, int val, int order) =>
        __nv_atomic_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_add(ref address, val, order, scope);

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static uint __nv_atomic_fetch_add(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static uint __nv_atomic_fetch_add(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAdd(ref address, val);
    }

    /// <summary>Atomically adds val to the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref uint address, uint val, int order) =>
        __nv_atomic_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_add(ref address, val, order, scope);

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static ulong __nv_atomic_fetch_add(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static ulong __nv_atomic_fetch_add(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAdd(ref address, val);
    }

    /// <summary>Atomically adds val to the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref ulong address, ulong val, int order) =>
        __nv_atomic_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_add(ref address, val, order, scope);

    /// <summary>Atomically adds val to the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static float __nv_atomic_fetch_add(ref float address, float val, int order) =>
        __nv_atomic_fetch_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static float __nv_atomic_fetch_add(ref float address, float val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAdd(ref address, val);
    }

    /// <summary>Atomically adds val to the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref float address, float val, int order) =>
        __nv_atomic_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref float address, float val, int order, int scope) =>
        __nv_atomic_fetch_add(ref address, val, order, scope);

    /// <summary>Atomically adds val to the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static double __nv_atomic_fetch_add(ref double address, double val, int order) =>
        __nv_atomic_fetch_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_add")]
    public static double __nv_atomic_fetch_add(ref double address, double val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAdd(ref address, val);
    }

    /// <summary>Atomically adds val to the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref double address, double val, int order) =>
        __nv_atomic_add(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically adds val to the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_add")]
    public static void __nv_atomic_add(ref double address, double val, int order, int scope) =>
        __nv_atomic_fetch_add(ref address, val, order, scope);

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static int __nv_atomic_fetch_sub(ref int address, int val, int order) =>
        __nv_atomic_fetch_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static int __nv_atomic_fetch_sub(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicSub(ref address, val);
    }

    /// <summary>Atomically subtracts val from the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref int address, int val, int order) =>
        __nv_atomic_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_sub(ref address, val, order, scope);

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static uint __nv_atomic_fetch_sub(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static uint __nv_atomic_fetch_sub(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicSub(ref address, val);
    }

    /// <summary>Atomically subtracts val from the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref uint address, uint val, int order) =>
        __nv_atomic_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_sub(ref address, val, order, scope);

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static ulong __nv_atomic_fetch_sub(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value, wrapping, and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static ulong __nv_atomic_fetch_sub(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return Interlocked.Add(ref CudaThread.Live(ref address), 0UL - val) + val;
    }

    /// <summary>Atomically subtracts val from the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref ulong address, ulong val, int order) =>
        __nv_atomic_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value, wrapping, without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_sub(ref address, val, order, scope);

    /// <summary>Atomically subtracts val from the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static float __nv_atomic_fetch_sub(ref float address, float val, int order) =>
        __nv_atomic_fetch_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static float __nv_atomic_fetch_sub(ref float address, float val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return AtomicSubFloat(ref address, val);
    }

    /// <summary>Atomically subtracts val from the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref float address, float val, int order) =>
        __nv_atomic_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On global memory denormal inputs and results flush to sign-preserving zero; on shared memory denormals are kept.
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref float address, float val, int order, int scope) =>
        __nv_atomic_fetch_sub(ref address, val, order, scope);

    /// <summary>Atomically subtracts val from the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static double __nv_atomic_fetch_sub(ref double address, double val, int order) =>
        __nv_atomic_fetch_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__nv_atomic_fetch_sub")]
    public static double __nv_atomic_fetch_sub(ref double address, double val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return AtomicSubDouble(ref address, val);
    }

    /// <summary>Atomically subtracts val from the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref double address, double val, int order) =>
        __nv_atomic_sub(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically subtracts val from the value without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_sub")]
    public static void __nv_atomic_sub(ref double address, double val, int order, int scope) =>
        __nv_atomic_fetch_sub(ref address, val, order, scope);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static int __nv_atomic_fetch_and(ref int address, int val, int order) =>
        __nv_atomic_fetch_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static int __nv_atomic_fetch_and(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAnd(ref address, val);
    }

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref int address, int val, int order) =>
        __nv_atomic_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_and(ref address, val, order, scope);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static uint __nv_atomic_fetch_and(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static uint __nv_atomic_fetch_and(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAnd(ref address, val);
    }

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref uint address, uint val, int order) =>
        __nv_atomic_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_and(ref address, val, order, scope);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static long __nv_atomic_fetch_and(ref long address, long val, int order) =>
        __nv_atomic_fetch_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static long __nv_atomic_fetch_and(ref long address, long val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return Interlocked.And(ref CudaThread.Live(ref address), val);
    }

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref long address, long val, int order) =>
        __nv_atomic_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref long address, long val, int order, int scope) =>
        __nv_atomic_fetch_and(ref address, val, order, scope);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static ulong __nv_atomic_fetch_and(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_and")]
    public static ulong __nv_atomic_fetch_and(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicAnd(ref address, val);
    }

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref ulong address, ulong val, int order) =>
        __nv_atomic_and(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value AND val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_and")]
    public static void __nv_atomic_and(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_and(ref address, val, order, scope);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static int __nv_atomic_fetch_or(ref int address, int val, int order) =>
        __nv_atomic_fetch_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static int __nv_atomic_fetch_or(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicOr(ref address, val);
    }

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref int address, int val, int order) =>
        __nv_atomic_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_or(ref address, val, order, scope);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static uint __nv_atomic_fetch_or(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static uint __nv_atomic_fetch_or(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicOr(ref address, val);
    }

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref uint address, uint val, int order) =>
        __nv_atomic_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_or(ref address, val, order, scope);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static long __nv_atomic_fetch_or(ref long address, long val, int order) =>
        __nv_atomic_fetch_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static long __nv_atomic_fetch_or(ref long address, long val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return Interlocked.Or(ref CudaThread.Live(ref address), val);
    }

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref long address, long val, int order) =>
        __nv_atomic_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref long address, long val, int order, int scope) =>
        __nv_atomic_fetch_or(ref address, val, order, scope);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static ulong __nv_atomic_fetch_or(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_or")]
    public static ulong __nv_atomic_fetch_or(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicOr(ref address, val);
    }

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref ulong address, ulong val, int order) =>
        __nv_atomic_or(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value OR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_or")]
    public static void __nv_atomic_or(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_or(ref address, val, order, scope);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static int __nv_atomic_fetch_xor(ref int address, int val, int order) =>
        __nv_atomic_fetch_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static int __nv_atomic_fetch_xor(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicXor(ref address, val);
    }

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref int address, int val, int order) =>
        __nv_atomic_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_xor(ref address, val, order, scope);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static uint __nv_atomic_fetch_xor(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static uint __nv_atomic_fetch_xor(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicXor(ref address, val);
    }

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref uint address, uint val, int order) =>
        __nv_atomic_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_xor(ref address, val, order, scope);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static long __nv_atomic_fetch_xor(ref long address, long val, int order) =>
        __nv_atomic_fetch_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static long __nv_atomic_fetch_xor(ref long address, long val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return Update(ref CudaThread.Live(ref address), val, static (old, val) => old ^ val);
    }

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref long address, long val, int order) =>
        __nv_atomic_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref long address, long val, int order, int scope) =>
        __nv_atomic_fetch_xor(ref address, val, order, scope);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static ulong __nv_atomic_fetch_xor(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_xor")]
    public static ulong __nv_atomic_fetch_xor(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicXor(ref address, val);
    }

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref ulong address, ulong val, int order) =>
        __nv_atomic_xor(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the value XOR val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_xor")]
    public static void __nv_atomic_xor(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_xor(ref address, val, order, scope);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static int __nv_atomic_fetch_min(ref int address, int val, int order) =>
        __nv_atomic_fetch_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static int __nv_atomic_fetch_min(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMin(ref address, val);
    }

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref int address, int val, int order) =>
        __nv_atomic_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_min(ref address, val, order, scope);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static uint __nv_atomic_fetch_min(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static uint __nv_atomic_fetch_min(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMin(ref address, val);
    }

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref uint address, uint val, int order) =>
        __nv_atomic_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_min(ref address, val, order, scope);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static long __nv_atomic_fetch_min(ref long address, long val, int order) =>
        __nv_atomic_fetch_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static long __nv_atomic_fetch_min(ref long address, long val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMin(ref address, val);
    }

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref long address, long val, int order) =>
        __nv_atomic_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref long address, long val, int order, int scope) =>
        __nv_atomic_fetch_min(ref address, val, order, scope);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static ulong __nv_atomic_fetch_min(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_min")]
    public static ulong __nv_atomic_fetch_min(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMin(ref address, val);
    }

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref ulong address, ulong val, int order) =>
        __nv_atomic_min(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the smaller of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_min")]
    public static void __nv_atomic_min(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_min(ref address, val, order, scope);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static int __nv_atomic_fetch_max(ref int address, int val, int order) =>
        __nv_atomic_fetch_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static int __nv_atomic_fetch_max(ref int address, int val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMax(ref address, val);
    }

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref int address, int val, int order) =>
        __nv_atomic_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref int address, int val, int order, int scope) =>
        __nv_atomic_fetch_max(ref address, val, order, scope);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static uint __nv_atomic_fetch_max(ref uint address, uint val, int order) =>
        __nv_atomic_fetch_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static uint __nv_atomic_fetch_max(ref uint address, uint val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMax(ref address, val);
    }

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref uint address, uint val, int order) =>
        __nv_atomic_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref uint address, uint val, int order, int scope) =>
        __nv_atomic_fetch_max(ref address, val, order, scope);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static long __nv_atomic_fetch_max(ref long address, long val, int order) =>
        __nv_atomic_fetch_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static long __nv_atomic_fetch_max(ref long address, long val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMax(ref address, val);
    }

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref long address, long val, int order) =>
        __nv_atomic_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref long address, long val, int order, int scope) =>
        __nv_atomic_fetch_max(ref address, val, order, scope);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static ulong __nv_atomic_fetch_max(ref ulong address, ulong val, int order) =>
        __nv_atomic_fetch_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_fetch_max")]
    public static ulong __nv_atomic_fetch_max(ref ulong address, ulong val, int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        return atomicMax(ref address, val);
    }

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref ulong address, ulong val, int order) =>
        __nv_atomic_max(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically stores the larger of the value and val without returning the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// </remarks>
    [CudaName("__nv_atomic_max")]
    public static void __nv_atomic_max(ref ulong address, ulong val, int order, int scope) =>
        __nv_atomic_fetch_max(ref address, val, order, scope);

    /// <summary>Atomically replaces the 4-, 8-, or 16-byte value at address with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Throws <see cref="NotSupportedException"/> for sizes other than 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_exchange_n")]
    public static T __nv_atomic_exchange_n<T>(ref T address, T val, int order)
        where T : unmanaged =>
        __nv_atomic_exchange_n<T>(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically replaces the 4-, 8-, or 16-byte value at address with val and returns the old value.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Throws <see cref="NotSupportedException"/> for sizes other than 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_exchange_n")]
    public static T __nv_atomic_exchange_n<T>(ref T address, T val, int order, int scope)
        where T : unmanaged
    {
        ValidateOrder(order);
        ValidateScope(scope);
        CudaThread.ThrowIfStopped();

        var size = Unsafe.SizeOf<T>();
        if (size == sizeof(uint))
        {
            return Exchange32(ref address, val);
        }

        if (size == sizeof(ulong))
        {
            return Exchange64(ref address, val);
        }

        if (size == Unsafe.SizeOf<UInt128>())
        {
            return Atomic128.Exchange(ref address, val);
        }

        throw new NotSupportedException(
            $"__nv_atomic_exchange supports 4-, 8-, and 16-byte types, not {typeof(T)} ({size} bytes).");
    }

    /// <summary>Atomically replaces the 4-, 8-, or 16-byte value at address with val and writes the old value to ret.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Throws <see cref="NotSupportedException"/> for sizes other than 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_exchange")]
    public static void __nv_atomic_exchange<T>(ref T address, ref T val, out T ret, int order)
        where T : unmanaged =>
        __nv_atomic_exchange<T>(ref address, ref val, out ret, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically replaces the 4-, 8-, or 16-byte value at address with val and writes the old value to ret.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Throws <see cref="NotSupportedException"/> for sizes other than 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_exchange")]
    public static void __nv_atomic_exchange<T>(ref T address, ref T val, out T ret, int order, int scope)
        where T : unmanaged
    {
        ref readonly var desired = ref CudaThread.Live(ref val);
        ret = __nv_atomic_exchange_n(ref address, desired, order, scope);
    }

    /// <summary>Atomically compares address with expected and stores desired on match, else updates expected.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Comparison is bitwise. The weak parameter is ignored, matching CUDA.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_compare_exchange")]
    public static bool __nv_atomic_compare_exchange<T>(ref T address, ref T expected, ref T desired, bool weak, int success_order, int failure_order)
        where T : unmanaged =>
        __nv_atomic_compare_exchange<T>(ref address, ref expected, ref desired, weak, success_order, failure_order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically compares address with expected and stores desired on match, else updates expected.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Comparison is bitwise. The weak parameter is ignored, matching CUDA.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_compare_exchange")]
    public static bool __nv_atomic_compare_exchange<T>(
        ref T address,
        ref T expected,
        ref T desired,
        bool weak,
        int success_order,
        int failure_order, int scope)
        where T : unmanaged
    {
        ref readonly var target = ref CudaThread.Live(ref desired);
        return __nv_atomic_compare_exchange_n(ref address, ref expected, target, weak, success_order, failure_order, scope);
    }

    /// <summary>Atomically compares address with expected and stores desired on match, else updates expected.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Comparison is bitwise. The weak parameter is ignored, matching CUDA.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_compare_exchange_n")]
    public static bool __nv_atomic_compare_exchange_n<T>(ref T address, ref T expected, T desired, bool weak, int success_order, int failure_order)
        where T : unmanaged =>
        __nv_atomic_compare_exchange_n<T>(ref address, ref expected, desired, weak, success_order, failure_order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically compares address with expected and stores desired on match, else updates expected.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Comparison is bitwise. The weak parameter is ignored, matching CUDA.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_compare_exchange_n")]
    public static bool __nv_atomic_compare_exchange_n<T>(
        ref T address,
        ref T expected,
        T desired,
        bool weak,
        int success_order,
        int failure_order, int scope)
        where T : unmanaged
    {
        ValidateOrder(success_order);
        ValidateOrder(failure_order);
        ValidateScope(scope);
        _ = weak;
        CudaThread.ThrowIfStopped();

        var size = Unsafe.SizeOf<T>();
        if (size == sizeof(ushort))
        {
            return CompareExchange16(ref address, ref expected, desired);
        }

        if (size == sizeof(uint))
        {
            return CompareExchange32(ref address, ref expected, desired);
        }

        if (size == sizeof(ulong))
        {
            return CompareExchange64(ref address, ref expected, desired);
        }

        if (size == Unsafe.SizeOf<UInt128>())
        {
            return Atomic128.TryCompareExchange(ref address, ref expected, desired);
        }

        throw new NotSupportedException(
            $"__nv_atomic_compare_exchange supports 2-, 4-, 8-, and 16-byte types, not {typeof(T)} ({size} bytes).");
    }

    /// <summary>Atomically reads a 1-, 2-, 4-, 8-, or 16-byte value from address into ret.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_RELEASE</c> and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_load")]
    public static void __nv_atomic_load<T>(ref T address, out T ret, int order)
        where T : unmanaged =>
        __nv_atomic_load<T>(ref address, out ret, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically reads a 1-, 2-, 4-, 8-, or 16-byte value from address into ret.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_RELEASE</c> and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_load")]
    public static void __nv_atomic_load<T>(ref T address, out T ret, int order, int scope)
        where T : unmanaged =>
        ret = __nv_atomic_load_n(ref address, order, scope);

    /// <summary>Atomically reads and returns a 1-, 2-, 4-, 8-, or 16-byte value from address.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_RELEASE</c> and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_load_n")]
    public static T __nv_atomic_load_n<T>(ref T address, int order)
        where T : unmanaged =>
        __nv_atomic_load_n<T>(ref address, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically reads and returns a 1-, 2-, 4-, 8-, or 16-byte value from address.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_RELEASE</c> and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_load_n")]
    public static T __nv_atomic_load_n<T>(ref T address, int order, int scope)
        where T : unmanaged
    {
        ValidateLoadOrder(order);
        ValidateScope(scope);
        CudaThread.ThrowIfStopped();

        var size = Unsafe.SizeOf<T>();
        if (size == Unsafe.SizeOf<UInt128>())
        {
            return Atomic128.Load(ref address);
        }

        if (order == __NV_ATOMIC_SEQ_CST)
        {
            Interlocked.MemoryBarrier();
        }

        if (size == sizeof(byte))
        {
            return Load8(ref address);
        }

        if (size == sizeof(ushort))
        {
            return Load16(ref address);
        }

        if (size == sizeof(uint))
        {
            return Load32(ref address);
        }

        if (size == sizeof(ulong))
        {
            return Load64(ref address);
        }

        throw new NotSupportedException(
            $"__nv_atomic_load supports 1-, 2-, 4-, 8-, and 16-byte types, not {typeof(T)} ({size} bytes).");
    }

    /// <summary>Atomically writes the 1-, 2-, 4-, 8-, or 16-byte value at val to address.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_CONSUME</c>, <c>__NV_ATOMIC_ACQUIRE</c>, and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_store")]
    public static void __nv_atomic_store<T>(ref T address, ref T val, int order)
        where T : unmanaged =>
        __nv_atomic_store<T>(ref address, ref val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically writes the 1-, 2-, 4-, 8-, or 16-byte value at val to address.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_CONSUME</c>, <c>__NV_ATOMIC_ACQUIRE</c>, and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_store")]
    public static void __nv_atomic_store<T>(ref T address, ref T val, int order, int scope)
        where T : unmanaged
    {
        ref readonly var desired = ref CudaThread.Live(ref val);
        __nv_atomic_store_n(ref address, desired, order, scope);
    }

    /// <summary>Atomically writes a 1-, 2-, 4-, 8-, or 16-byte value to address.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_CONSUME</c>, <c>__NV_ATOMIC_ACQUIRE</c>, and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_store_n")]
    public static void __nv_atomic_store_n<T>(ref T address, T val, int order)
        where T : unmanaged =>
        __nv_atomic_store_n<T>(ref address, val, order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Atomically writes a 1-, 2-, 4-, 8-, or 16-byte value to address.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// Rejects <c>__NV_ATOMIC_CONSUME</c>, <c>__NV_ATOMIC_ACQUIRE</c>, and <c>__NV_ATOMIC_ACQ_REL</c> with <see cref="ArgumentOutOfRangeException"/>.
    /// Throws <see cref="NotSupportedException"/> for sizes other than 1, 2, 4, 8, or 16 bytes.
    /// </remarks>
    [CudaName("__nv_atomic_store_n")]
    public static void __nv_atomic_store_n<T>(ref T address, T val, int order, int scope)
        where T : unmanaged
    {
        ValidateStoreOrder(order);
        ValidateScope(scope);
        CudaThread.ThrowIfStopped();

        var size = Unsafe.SizeOf<T>();
        if (size == Unsafe.SizeOf<UInt128>())
        {
            Atomic128.Store(ref address, val);
            return;
        }

        var seqCst = order == __NV_ATOMIC_SEQ_CST;
        if (size == sizeof(byte))
        {
            Store8(ref address, val, seqCst);
            return;
        }

        if (size == sizeof(ushort))
        {
            Store16(ref address, val, seqCst);
            return;
        }

        if (size == sizeof(uint))
        {
            Store32(ref address, val, seqCst);
            return;
        }

        if (size == sizeof(ulong))
        {
            Store64(ref address, val, seqCst);
            return;
        }

        throw new NotSupportedException(
            $"__nv_atomic_store supports 1-, 2-, 4-, 8-, and 16-byte types, not {typeof(T)} ({size} bytes).");
    }

    /// <summary>Establishes memory ordering according to order and scope.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On the processor, non-relaxed orders emit a full memory barrier regardless of scope.
    /// </remarks>
    [CudaName("__nv_atomic_thread_fence")]
    public static void __nv_atomic_thread_fence(int order) =>
        __nv_atomic_thread_fence(order, __NV_THREAD_SCOPE_SYSTEM);

    /// <summary>Establishes memory ordering according to order and scope.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, 5.4.5.2 "Built-in Atomic Functions".
    /// On the processor, non-relaxed orders emit a full memory barrier regardless of scope.
    /// </remarks>
    [CudaName("__nv_atomic_thread_fence")]
    public static void __nv_atomic_thread_fence(int order, int scope)
    {
        ValidateOrder(order);
        ValidateScope(scope);
        CudaThread.ThrowIfStopped();
        if (order != __NV_ATOMIC_RELAXED)
        {
            Interlocked.MemoryBarrier();
        }
    }

    internal static void ValidateOrder(int order)
    {
        switch (order)
        {
            case __NV_ATOMIC_RELAXED:
            case __NV_ATOMIC_CONSUME:
            case __NV_ATOMIC_ACQUIRE:
            case __NV_ATOMIC_RELEASE:
            case __NV_ATOMIC_ACQ_REL:
            case __NV_ATOMIC_SEQ_CST:
                return;
            default:
                throw new ArgumentOutOfRangeException(nameof(order), order, "Unknown atomic memory order.");
        }
    }

    internal static void ValidateScope(int scope)
    {
        switch (scope)
        {
            case __NV_THREAD_SCOPE_THREAD:
            case __NV_THREAD_SCOPE_BLOCK:
            case __NV_THREAD_SCOPE_CLUSTER:
            case __NV_THREAD_SCOPE_DEVICE:
            case __NV_THREAD_SCOPE_SYSTEM:
                return;
            default:
                throw new ArgumentOutOfRangeException(nameof(scope), scope, "Unknown atomic thread scope.");
        }
    }

    private static void ValidateLoadOrder(int order)
    {
        ValidateOrder(order);
        switch (order)
        {
            case __NV_ATOMIC_RELAXED:
            case __NV_ATOMIC_CONSUME:
            case __NV_ATOMIC_ACQUIRE:
            case __NV_ATOMIC_SEQ_CST:
                return;
            default:
                throw new ArgumentOutOfRangeException(
                    nameof(order),
                    order,
                    "Atomic load order cannot be __NV_ATOMIC_RELEASE or __NV_ATOMIC_ACQ_REL.");
        }
    }

    private static void ValidateStoreOrder(int order)
    {
        ValidateOrder(order);
        switch (order)
        {
            case __NV_ATOMIC_RELAXED:
            case __NV_ATOMIC_RELEASE:
            case __NV_ATOMIC_SEQ_CST:
                return;
            default:
                throw new ArgumentOutOfRangeException(
                    nameof(order),
                    order,
                    "Atomic store order cannot be __NV_ATOMIC_CONSUME, __NV_ATOMIC_ACQUIRE, or __NV_ATOMIC_ACQ_REL.");
        }
    }

    private static float AtomicSubFloat(ref float address, float val)
    {
        CudaThread.ThrowIfStopped();
        var shared = SharedMemory.Contains(ref address);
        var old = Volatile.Read(ref address);
        while (true)
        {
            var difference = shared ? old - val : CudaFloatFtz.__fsub_rn(old, val);
            var found = Interlocked.CompareExchange(ref address, difference, old);
            if (BitConverter.SingleToInt32Bits(found) == BitConverter.SingleToInt32Bits(old))
            {
                return old;
            }

            old = found;
        }
    }

    private static double AtomicSubDouble(ref double address, double val)
    {
        CudaThread.ThrowIfStopped();
        var old = Volatile.Read(ref address);
        while (true)
        {
            var found = Interlocked.CompareExchange(ref address, old - val, old);
            if (BitConverter.DoubleToInt64Bits(found) == BitConverter.DoubleToInt64Bits(old))
            {
                return old;
            }

            old = found;
        }
    }

    private static T Exchange32<T>(ref T address, T val)
        where T : unmanaged =>
        Unsafe.BitCast<uint, T>(Interlocked.Exchange(ref AtomicBits.As<T, uint>(ref address), Unsafe.BitCast<T, uint>(val)));

    private static T Exchange64<T>(ref T address, T val)
        where T : unmanaged =>
        Unsafe.BitCast<ulong, T>(Interlocked.Exchange(ref AtomicBits.As<T, ulong>(ref address), Unsafe.BitCast<T, ulong>(val)));

    private static T Load8<T>(ref T address)
        where T : unmanaged =>
        Unsafe.BitCast<byte, T>(Volatile.Read(ref AtomicBits.As<T, byte>(ref address)));

    private static T Load16<T>(ref T address)
        where T : unmanaged =>
        Unsafe.BitCast<ushort, T>(Volatile.Read(ref AtomicBits.As<T, ushort>(ref address)));

    private static T Load32<T>(ref T address)
        where T : unmanaged =>
        Unsafe.BitCast<uint, T>(Volatile.Read(ref AtomicBits.As<T, uint>(ref address)));

    private static T Load64<T>(ref T address)
        where T : unmanaged =>
        Unsafe.BitCast<ulong, T>(Volatile.Read(ref AtomicBits.As<T, ulong>(ref address)));

    private static bool CompareExchange16<T>(ref T address, ref T expected, T desired)
        where T : unmanaged
    {
        var expBits = Unsafe.BitCast<T, ushort>(expected);
        var oldBits = Interlocked.CompareExchange(ref AtomicBits.As<T, ushort>(ref address), Unsafe.BitCast<T, ushort>(desired), expBits);
        if (oldBits == expBits)
        {
            return true;
        }

        expected = Unsafe.BitCast<ushort, T>(oldBits);
        return false;
    }

    private static bool CompareExchange32<T>(ref T address, ref T expected, T desired)
        where T : unmanaged
    {
        var expBits = Unsafe.BitCast<T, uint>(expected);
        var oldBits = Interlocked.CompareExchange(ref AtomicBits.As<T, uint>(ref address), Unsafe.BitCast<T, uint>(desired), expBits);
        if (oldBits == expBits)
        {
            return true;
        }

        expected = Unsafe.BitCast<uint, T>(oldBits);
        return false;
    }

    private static bool CompareExchange64<T>(ref T address, ref T expected, T desired)
        where T : unmanaged
    {
        var expBits = Unsafe.BitCast<T, ulong>(expected);
        var oldBits = Interlocked.CompareExchange(ref AtomicBits.As<T, ulong>(ref address), Unsafe.BitCast<T, ulong>(desired), expBits);
        if (oldBits == expBits)
        {
            return true;
        }

        expected = Unsafe.BitCast<ulong, T>(oldBits);
        return false;
    }

    private static void Store8<T>(ref T address, T val, bool seqCst)
        where T : unmanaged
    {
        ref var slot = ref AtomicBits.As<T, byte>(ref address);
        var bits = Unsafe.BitCast<T, byte>(val);
        if (seqCst)
        {
            _ = Interlocked.Exchange(ref slot, bits);
        }
        else
        {
            Volatile.Write(ref slot, bits);
        }
    }

    private static void Store16<T>(ref T address, T val, bool seqCst)
        where T : unmanaged
    {
        ref var slot = ref AtomicBits.As<T, ushort>(ref address);
        var bits = Unsafe.BitCast<T, ushort>(val);
        if (seqCst)
        {
            _ = Interlocked.Exchange(ref slot, bits);
        }
        else
        {
            Volatile.Write(ref slot, bits);
        }
    }

    private static void Store32<T>(ref T address, T val, bool seqCst)
        where T : unmanaged
    {
        ref var slot = ref AtomicBits.As<T, uint>(ref address);
        var bits = Unsafe.BitCast<T, uint>(val);
        if (seqCst)
        {
            _ = Interlocked.Exchange(ref slot, bits);
        }
        else
        {
            Volatile.Write(ref slot, bits);
        }
    }

    private static void Store64<T>(ref T address, T val, bool seqCst)
        where T : unmanaged
    {
        ref var slot = ref AtomicBits.As<T, ulong>(ref address);
        var bits = Unsafe.BitCast<T, ulong>(val);
        if (seqCst)
        {
            _ = Interlocked.Exchange(ref slot, bits);
        }
        else
        {
            Volatile.Write(ref slot, bits);
        }
    }
}
