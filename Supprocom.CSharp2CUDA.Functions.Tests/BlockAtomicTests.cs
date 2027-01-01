using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>Atomics among the threads of running blocks.</summary>
public sealed class BlockAtomicTests
{
    [Fact]
    public void HistogramInSharedMemory()
    {
        var input = Enumerable.Range(0, 4 * 4096).Select(i => (byte)((i * 37) + (i / 11))).ToArray();
        var histograms = new int[4 * 256];

        launch(4, 256, () =>
        {
            var hist = sharedArray<int>("hist", 256);
            hist[(int)threadIdx.x] = 0;
            __syncthreads();
            var first = (int)(blockIdx.x * 4096);
            for (var i = (int)threadIdx.x; i < 4096; i += (int)blockDim.x)
            {
                atomicAdd(ref hist[input[first + i]], 1);
            }

            __syncthreads();
            if (threadIdx.x < 256)
            {
                histograms[((int)blockIdx.x * 256) + (int)threadIdx.x] = hist[(int)threadIdx.x];
            }
        });

        var expected = input.Chunk(4096).SelectMany(chunk =>
            Enumerable.Range(0, 256).Select(value => chunk.Count(x => x == value)));
        Assert.Equal(expected, histograms);
    }

    /// <summary>The guide's __nanosleep example, a mutex with exponential back-off.</summary>
    [Fact]
    public void TheGuidesMutexLetsOneThreadAtATimeIn()
    {
        uint mutex = 0;
        var unguarded = 0;

        launch(2, 64, () =>
        {
            for (var round = 0; round < 10; round++)
            {
                MutexLock(ref mutex);
                var read = Volatile.Read(ref unguarded);
                Thread.Yield();
                Volatile.Write(ref unguarded, read + 1);
                MutexUnlock(ref mutex);
            }
        });

        Assert.Equal((2 * 64 * 10, 0u), (unguarded, mutex));
    }

    /// <summary>
    /// Thread 0 takes the lock and throws without giving it back. The others spin on one call, which has to end
    /// them, or launch never returns.
    /// </summary>
    [Theory]
    [InlineData("atomicCAS")]
    [InlineData("atomicExch")]
    [InlineData("atomicAdd of int")]
    [InlineData("atomicAdd of float")]
    [InlineData("atomicAdd of double")]
    [InlineData("__threadfence")]
    [InlineData("__threadfence_block")]
    [InlineData("__threadfence_system")]
    public async Task AFailedLaunchEndsAThreadThatSpins(string spin)
    {
        var taken = 0;
        var single = 0f;
        var wide = 0.0;
        Func<bool> isTaken = spin switch
        {
            "atomicCAS" => () => atomicCAS(ref taken, 0, 1) != 0,
            "atomicExch" => () => atomicExch(ref taken, 1) != 0,
            "atomicAdd of int" => () => atomicAdd(ref taken, 0) != 0,
            "atomicAdd of float" => () => atomicAdd(ref single, 0f) != 0,
            "atomicAdd of double" => () => atomicAdd(ref wide, 0.0) != 0,
            "__threadfence" => () => Fenced(__threadfence),
            "__threadfence_block" => () => Fenced(__threadfence_block),
            _ => () => Fenced(__threadfence_system),
        };

        var run = Task.Run(() => launch(1, 3, () =>
        {
            ref var held = ref shared<int>("held");
            if (threadIdx.x == 0)
            {
                taken = 1;
                single = 1;
                wide = 1;
                Volatile.Write(ref held, 1);
                throw new ArithmeticException();
            }

            while (Volatile.Read(ref held) == 0)
            {
                Thread.Yield();
            }

            while (isTaken())
            {
            }
        }));

        await Assert.ThrowsAsync<ArithmeticException>(() => run.WaitAsync(TimeSpan.FromSeconds(60)));

        static bool Fenced(Action fence)
        {
            fence();
            return true;
        }
    }

    private static void MutexLock(ref uint mutex)
    {
        var ns = 8u;
        while (atomicCAS(ref mutex, 0, 1) == 1)
        {
            __nanosleep(ns);
            if (ns < 256)
            {
                ns *= 2;
            }
        }
    }

    private static void MutexUnlock(ref uint mutex) => atomicExch(ref mutex, 0);
}
