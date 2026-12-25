using Xunit;
using static Supprocom.CSharp2CUDA.Emulation.Cuda;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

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
                var read = volatileLoad(ref unguarded);
                Thread.Yield();
                volatileStore(ref unguarded, read + 1);
                MutexUnlock(ref mutex);
            }
        });

        Assert.Equal((2 * 64 * 10, 0u), (unguarded, mutex));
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
