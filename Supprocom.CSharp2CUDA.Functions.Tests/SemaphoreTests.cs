using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SemaphoreTests
{
    [Fact]
    public void DefaultsAndMaxMatchCcclContract()
    {
        var counting = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var binaryLike = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_device, 0, leastMaxValue: 1);
        var binary = new CudaBinarySemaphore(cuda_thread_scope.thread_scope_system);

        Assert.Equal(nint.MaxValue, counting.max());
        Assert.Equal((nint)1, binaryLike.max());
        Assert.Equal((nint)1, binary.max());
        Assert.False(counting.try_acquire());
        Assert.False(binary.try_acquire());
    }

    [Fact]
    public void ReleaseAcquireAndTimedOperationsWork()
    {
        var sem = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block, desired: 1);

        Assert.True(sem.try_acquire());
        Assert.False(sem.try_acquire());
        Assert.False(sem.try_acquire_for(TimeSpan.FromMilliseconds(15)));
        Assert.False(sem.try_acquire_until(DateTimeOffset.UtcNow.AddMilliseconds(15)));

        sem.release(2);
        Assert.True(sem.try_acquire_for(TimeSpan.FromSeconds(1)));
        Assert.True(sem.try_acquire_until(DateTimeOffset.UtcNow.AddSeconds(1)));
        Assert.False(sem.try_acquire());
    }

    [Fact]
    public void BinarySemaphoreRejectsOverflowAndNegativeUpdates()
    {
        var binary = new CudaBinarySemaphore(cuda_thread_scope.thread_scope_block, desired: 1);

        _ = Assert.Throws<InvalidOperationException>(() => binary.release(1));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => binary.release(-1));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CudaBinarySemaphore(cuda_thread_scope.thread_scope_block, desired: 2));
    }

    [Fact]
    public void CoordinatesProducerAndConsumerAcrossKernelThreads()
    {
        var sem = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var payload = 0;
        var observed = 0;

        CudaCalls.launch(1, 2, () =>
        {
            if (CudaCalls.threadIdx.x == 0)
            {
                payload = 42;
                sem.release();
            }
            else
            {
                sem.acquire();
                observed = payload;
            }
        });

        Assert.Equal(42, observed);
    }

    [Fact]
    public void DeadlockInsideLaunchThrowsInvalidOperationException()
    {
        var sem = new CudaBinarySemaphore(cuda_thread_scope.thread_scope_block);

        var ex = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 2, () => sem.acquire()));

        Assert.Contains("Deadlock", ex.Message, StringComparison.Ordinal);
    }
}
