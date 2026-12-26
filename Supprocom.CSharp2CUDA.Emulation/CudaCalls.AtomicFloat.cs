using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Emulation;

public static partial class CudaCalls
{
    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd and "Atomic Functions Denormals Behavior"; PTX ISA, atom.
    /// The sum is rounded to nearest, ties to even. Whatever -ftz says, on global memory a denormal input or sum
    /// counts as a zero with its sign, and on shared memory denormals are kept.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static float atomicAdd(ref float address, float val)
    {
        CudaThread.ThrowIfStopped();
        var shared = SharedMemory.Contains(ref address);
        var old = Volatile.Read(ref address);
        while (true)
        {
            var sum = shared ? old + val : CudaFloatFtz.__fadd_rn(old, val);

            // CompareExchange compares the bits, so a NaN at address matches itself.
            var found = Interlocked.CompareExchange(ref address, sum, old);
            if (BitConverter.SingleToInt32Bits(found) == BitConverter.SingleToInt32Bits(old))
            {
                return old;
            }

            old = found;
        }
    }

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd and "Atomic Functions Denormals Behavior"; PTX ISA, atom.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static float atomicAdd_block(ref float address, float val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd and "Atomic Functions Denormals Behavior"; PTX ISA, atom.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static float atomicAdd_system(ref float address, float val) => atomicAdd(ref address, val);

    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static double atomicAdd(ref double address, double val)
    {
        CudaThread.ThrowIfStopped();
        var old = Volatile.Read(ref address);
        while (true)
        {
            var found = Interlocked.CompareExchange(ref address, old + val, old);
            if (BitConverter.DoubleToInt64Bits(found) == BitConverter.DoubleToInt64Bits(old))
            {
                return old;
            }

            old = found;
        }
    }

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static double atomicAdd_block(ref double address, double val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; PTX ISA, atom. The sum is rounded to nearest, ties to even.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static double atomicAdd_system(ref double address, double val) => atomicAdd(ref address, val);

    /// <summary>Converts a single-precision float to bfloat16, rounding to nearest with ties to even.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Bfloat16 Conversion Functions.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__float2bfloat16")]
    public static BFloat16 __float2bfloat16(float a) => BFloat16.FromSingle(a);

    /// <summary>Converts a bfloat16 value to single-precision float.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA Math API, Bfloat16 Conversion Functions.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("__bfloat162float")]
    public static float __bfloat162float(BFloat16 a) => a.ToSingle();

    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; IEEE 754 binary16.
    /// The sum is rounded to nearest, ties to even. NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static Half atomicAdd(ref Half address, Half val)
    {
        CudaThread.ThrowIfStopped();
        ref var bits = ref AtomicBits.As<Half, ushort>(ref address);
        var oldBits = Volatile.Read(ref bits);
        while (true)
        {
            var old = BitConverter.UInt16BitsToHalf(oldBits);
            var sumBits = BitConverter.HalfToUInt16Bits(old + val);
            var foundBits = Interlocked.CompareExchange(ref bits, sumBits, oldBits);
            if (foundBits == oldBits)
            {
                return old;
            }

            oldBits = foundBits;
        }
    }

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; IEEE 754 binary16.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static Half atomicAdd_block(ref Half address, Half val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; IEEE 754 binary16.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static Half atomicAdd_system(ref Half address, Half val) => atomicAdd(ref address, val);

    /// <summary>Adds each lane of val to the matching lane at address and returns the old lanes.</summary>
    /// <remarks>
    /// Result: exact per lane.
    /// Source: CUDA C++ Programming Guide, atomicAdd; IEEE 754 binary16.
    /// Per CUDA semantics, atomicity is guaranteed per 16-bit lane, not across both lanes together.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static Half2 atomicAdd(ref Half2 address, Half2 val) =>
        new()
        {
            x = atomicAdd(ref address.x, val.x),
            y = atomicAdd(ref address.y, val.y),
        };

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact per lane.
    /// Source: CUDA C++ Programming Guide, atomicAdd; IEEE 754 binary16.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static Half2 atomicAdd_block(ref Half2 address, Half2 val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact per lane.
    /// Source: CUDA C++ Programming Guide, atomicAdd; IEEE 754 binary16.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static Half2 atomicAdd_system(ref Half2 address, Half2 val) => atomicAdd(ref address, val);

    /// <summary>Adds val to what is at address, in one atomic step, and returns what was there before.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; CUDA Math API, Bfloat16.
    /// The sum is rounded to nearest, ties to even. NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static BFloat16 atomicAdd(ref BFloat16 address, BFloat16 val)
    {
        CudaThread.ThrowIfStopped();
        ref var bits = ref AtomicBits.As<BFloat16, ushort>(ref address);
        var oldBits = Volatile.Read(ref bits);
        while (true)
        {
            var old = new BFloat16(oldBits);
            var sum = BFloat16.FromSingle(old.ToSingle() + val.ToSingle());
            var foundBits = Interlocked.CompareExchange(ref bits, sum.Bits, oldBits);
            if (foundBits == oldBits)
            {
                return old;
            }

            oldBits = foundBits;
        }
    }

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; CUDA Math API, Bfloat16.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static BFloat16 atomicAdd_block(ref BFloat16 address, BFloat16 val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact.
    /// Source: CUDA C++ Programming Guide, atomicAdd; CUDA Math API, Bfloat16.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static BFloat16 atomicAdd_system(ref BFloat16 address, BFloat16 val) => atomicAdd(ref address, val);

    /// <summary>Adds each lane of val to the matching lane at address and returns the old lanes.</summary>
    /// <remarks>
    /// Result: exact per lane.
    /// Source: CUDA C++ Programming Guide, atomicAdd; CUDA Math API, Bfloat16.
    /// Per CUDA semantics, atomicity is guaranteed per 16-bit lane, not across both lanes together.
    /// NaN bit patterns are unspecified.
    /// </remarks>
    [CudaName("atomicAdd")]
    public static BFloat16x2 atomicAdd(ref BFloat16x2 address, BFloat16x2 val) =>
        new()
        {
            x = atomicAdd(ref address.x, val.x),
            y = atomicAdd(ref address.y, val.y),
        };

    /// <summary>The same as atomicAdd: the block scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact per lane.
    /// Source: CUDA C++ Programming Guide, atomicAdd; CUDA Math API, Bfloat16.
    /// </remarks>
    [CudaName("atomicAdd_block")]
    public static BFloat16x2 atomicAdd_block(ref BFloat16x2 address, BFloat16x2 val) => atomicAdd(ref address, val);

    /// <summary>The same as atomicAdd: the system scope makes no difference on the processor.</summary>
    /// <remarks>
    /// Result: exact per lane.
    /// Source: CUDA C++ Programming Guide, atomicAdd; CUDA Math API, Bfloat16.
    /// </remarks>
    [CudaName("atomicAdd_system")]
    public static BFloat16x2 atomicAdd_system(ref BFloat16x2 address, BFloat16x2 val) => atomicAdd(ref address, val);
}
