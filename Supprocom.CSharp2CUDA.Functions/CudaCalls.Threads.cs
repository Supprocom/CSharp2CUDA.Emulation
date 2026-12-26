using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Gets the index of the calling thread within its block.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("threadIdx")]
    public static uint3 threadIdx => CudaThread.Current.ThreadIdx;

    /// <summary>Gets the index of the calling thread's block within the grid.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("blockIdx")]
    public static uint3 blockIdx => CudaThread.Current.Block.BlockIdx;

    /// <summary>Gets the number of threads of a block in each dimension.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("blockDim")]
    public static dim3 blockDim => CudaThread.Current.Block.BlockDim;

    /// <summary>Gets the number of blocks of the grid in each dimension.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("gridDim")]
    public static dim3 gridDim => CudaThread.Current.Block.GridDim;

    /// <summary>Gets the number of threads of a warp, which is 32.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("warpSize")]
    public static int warpSize
    {
        get
        {
            _ = CudaThread.Current;
            return ThreadBlock.WarpSize;
        }
    }

    /// <summary>
    /// Runs <paramref name="kernel"/> once in every thread of every block of the grid and returns when all have
    /// finished.
    /// </summary>
    /// <param name="grid">The number of blocks.</param>
    /// <param name="block">The number of threads of a block.</param>
    /// <param name="kernel">What each thread does.</param>
    /// <remarks>
    /// <para>
    /// Every thread of a block is a thread of the operating system with .NET's default stack size, which the
    /// environment variable DOTNET_Thread_DefaultStackSize sets. When the effective cluster size is (1, 1, 1),
    /// blocks run one after another, x fastest; otherwise all blocks of one cluster run at the same time and
    /// clusters run one after another, x fastest. A grid, block, or cluster with a component of 0 throws
    /// <see cref="ArgumentException"/>. An exception in one thread stops the others at their next barrier, warp
    /// call, atomic, fence, volatileLoad or __nanosleep and is thrown here. So is an
    /// <see cref="InvalidOperationException"/> when every unfinished thread of a block or cluster waits in a
    /// barrier or warp call and none can complete.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, Programming Model and C++ Language Extensions.</para>
    /// </remarks>
    [CudaName("<<<grid, block, sharedBytes>>>")]
    public static void launch(dim3 grid, dim3 block, Action kernel) => DeviceRuntime.Launch(grid, block, 0, kernel);

    /// <summary>Runs a kernel as the other overload does, with dynamic shared memory for every block.</summary>
    /// <param name="grid">The number of blocks.</param>
    /// <param name="block">The number of threads of a block.</param>
    /// <param name="sharedBytes">The bytes that <c>sharedDynamic</c> gives.</param>
    /// <param name="kernel">What each thread does.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "__shared__ Memory".</para>
    /// </remarks>
    [CudaName("<<<grid, block, sharedBytes>>>")]
    public static void launch(dim3 grid, dim3 block, int sharedBytes, Action kernel) =>
        DeviceRuntime.Launch(grid, block, sharedBytes, kernel);

    /// <summary>Waits until every unfinished thread of the block has reached this call.</summary>
    /// <remarks>
    /// <para>
    /// CUDA leaves undefined what happens when not all unfinished threads reach the same call. Here another
    /// barrier call meeting it, or a deadlock, throws <see cref="InvalidOperationException"/>. Two
    /// <c>__syncthreads</c> calls at different places of a kernel aren't told apart.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Thread Block Synchronization Functions".</para>
    /// </remarks>
    [CudaName("__syncthreads")]
    public static void __syncthreads() => MeetBlock("__syncthreads", predicate: 0);

    /// <summary>A barrier like <c>__syncthreads</c> that counts the threads whose predicate isn't 0.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Thread Block Synchronization Functions".</para>
    /// </remarks>
    [CudaName("__syncthreads_count")]
    public static int __syncthreads_count(int predicate) =>
        MeetBlock("__syncthreads_count", predicate).Nonzero;

    /// <summary>A barrier that returns 1 if the predicate isn't 0 in any waiting thread, else 0.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Thread Block Synchronization Functions".</para>
    /// </remarks>
    [CudaName("__syncthreads_or")]
    public static int __syncthreads_or(int predicate) =>
        MeetBlock("__syncthreads_or", predicate).Nonzero != 0 ? 1 : 0;

    /// <summary>A barrier that returns 1 if the predicate isn't 0 in every waiting thread, else 0.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Thread Block Synchronization Functions".</para>
    /// </remarks>
    [CudaName("__syncthreads_and")]
    public static int __syncthreads_and(int predicate)
    {
        var meeting = MeetBlock("__syncthreads_and", predicate);
        return meeting.Nonzero == meeting.Arrived.Count ? 1 : 0;
    }

    /// <summary>A memory fence for all threads of the device.</summary>
    /// <remarks>
    /// <para>Here it is a full fence of the processor. It makes no write visible by itself.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("__threadfence")]
    public static void __threadfence()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>A memory fence for the threads of the calling thread's block.</summary>
    /// <remarks>
    /// <para>Here it is a full fence of the processor.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("__threadfence_block")]
    public static void __threadfence_block()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>A memory fence for all threads of the device, the host and other devices.</summary>
    /// <remarks>
    /// <para>Here it is a full fence of the processor.</para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("__threadfence_system")]
    public static void __threadfence_system()
    {
        CudaThread.ThrowIfStopped();
        Interlocked.MemoryBarrier();
    }

    /// <summary>Suspends the calling thread for about the given time.</summary>
    /// <remarks>
    /// <para>
    /// .NET sleeps in whole milliseconds: below one millisecond the thread only gives up its processor. CUDA
    /// sleeps at most about one millisecond.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "__nanosleep()".</para>
    /// </remarks>
    [CudaName("__nanosleep")]
    public static void __nanosleep(uint nanoseconds)
    {
        CudaThread.ThrowIfStopped();
        Thread.Sleep(TimeSpan.FromTicks(nanoseconds / TimeSpan.NanosecondsPerTick));
    }

    /// <summary>Aborts the running kernel and throws <see cref="InvalidOperationException"/> from <c>launch</c>.</summary>
    /// <remarks>
    /// <para>
    /// Inside <c>launch</c>, this stops the other threads at their next barrier, warp call, atomic, fence,
    /// volatile or cache-hint load, or <c>__nanosleep</c>, prevents further blocks from running, and throws
    /// <see cref="InvalidOperationException"/> from <c>launch</c>. Unlike a CUDA device context, subsequent
    /// launches in the same process still run. Outside <c>launch</c>, it throws <see cref="InvalidOperationException"/>.
    /// </para>
    /// <para>Result: exact; aborts execution.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Trap Function".</para>
    /// </remarks>
    [DoesNotReturn]
    [CudaName("__trap")]
    public static void __trap()
    {
        if (CudaThread.Running is { } thread)
        {
            thread.Block.Trap(thread);
        }

        throw new InvalidOperationException("Execution was aborted by __trap().");
    }

    /// <summary>The low 32 bits of a counter that only counts up, then wraps.</summary>
    /// <remarks>
    /// <para>
    /// It counts the steps of .NET's Stopwatch, not the clock cycles of a card, so its values can't be compared
    /// with a card's. CUDA's return type is clock_t, whose size depends on the platform.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.0, "Time Function"; PTX ISA, %clock.</para>
    /// </remarks>
    [CudaName("clock")]
    public static int clock() => unchecked((int)Stopwatch.GetTimestamp());

    /// <summary>A counter that only counts up.</summary>
    /// <remarks>
    /// <para>
    /// It counts the steps of .NET's Stopwatch, not the clock cycles of a card, so its values can't be compared
    /// with a card's.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA C++ Programming Guide 13.0, "Time Function".</para>
    /// </remarks>
    [CudaName("clock64")]
    public static long clock64() => Stopwatch.GetTimestamp();

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static bool volatileLoad(ref bool location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref bool location, bool value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static sbyte volatileLoad(ref sbyte location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref sbyte location, sbyte value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static byte volatileLoad(ref byte location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref byte location, byte value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static short volatileLoad(ref short location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref short location, short value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static ushort volatileLoad(ref ushort location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref ushort location, ushort value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static int volatileLoad(ref int location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref int location, int value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static uint volatileLoad(ref uint location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref uint location, uint value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static long volatileLoad(ref long location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref long location, long value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static ulong volatileLoad(ref ulong location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref ulong location, ulong value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static float volatileLoad(ref float location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref float location, float value) => Volatile.Write(ref location, value);

    /// <summary>Reads through a <c>volatile</c> pointer: the read happens, and before what follows it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static double volatileLoad(ref double location)
    {
        CudaThread.ThrowIfStopped();
        return Volatile.Read(ref location);
    }

    /// <summary>Writes through a <c>volatile</c> pointer: the write happens, and after what comes before it.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Memory Fence Functions".</para>
    /// </remarks>
    [CudaName("volatile")]
    public static void volatileStore(ref double location, double value) => Volatile.Write(ref location, value);

    private static BlockMeeting MeetBlock(string call, int predicate)
    {
        var thread = CudaThread.Current;
        return thread.Block.MeetBlock(thread, call, predicate != 0);
    }
}
