using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>A launch ends whatever its threads wait for: it finishes, or it throws.</summary>
public sealed class WaitTests
{
    [Fact]
    public async Task ThreadsThatWaitInDifferentKindsOfCallsAreADeadlock()
    {
        var error = await Fails(2, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            if (CudaCalls.threadIdx.x == 0)
            {
                CudaCalls.__syncthreads();
            }
            else
            {
                bar.arrive_and_wait();
            }
        });

        Assert.Contains("Deadlock in block (0, 0, 0)", error.Message, StringComparison.Ordinal);
        Assert.Contains("__syncthreads", error.Message, StringComparison.Ordinal);
        Assert.Contains("cuda::barrier", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AThreadThatWaitsForASemaphoreAndOneThatWaitsForTheBlockAreADeadlock()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var error = await Fails(2, () =>
        {
            if (CudaCalls.threadIdx.x == 0)
            {
                CudaCalls.__syncthreads();
            }
            else
            {
                semaphore.acquire();
            }
        });

        Assert.Contains("__syncthreads", error.Message, StringComparison.Ordinal);
        Assert.Contains("cuda::counting_semaphore::acquire", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1_000_000u)]
    public async Task AThreadThatSpinsOnTryWaitAndOneThatWaitsForTheBlockAreADeadlock(uint sleep)
    {
        var error = await Fails(2, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            if (CudaCalls.threadIdx.x == 0)
            {
                CudaCalls.__syncthreads();
            }
            else
            {
                var token = bar.arrive()._token;
                while (!CudaCalls.__mbarrier_try_wait(ref CudaCalls.barrier_native_handle(ref bar), token, sleep))
                {
                }
            }
        });

        Assert.Contains("Deadlock", error.Message, StringComparison.Ordinal);
        Assert.Contains("__mbarrier_try_wait", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AFailedTryAcquireBeforeTheSpinDoesNotHideTheDeadlock()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var error = await Fails(1, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            var token = bar.arrive()._token;
            _ = semaphore.try_acquire();
            while (!CudaCalls.__mbarrier_try_wait(ref CudaCalls.barrier_native_handle(ref bar), token, 0))
            {
            }
        });

        Assert.Contains("__mbarrier_try_wait", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AThreadThatSpinsOnTestWaitEndsWithTheLaunch()
    {
        var error = await Fails(2, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            if (CudaCalls.threadIdx.x == 0)
            {
                throw new InvalidOperationException("The other thread's error.");
            }

            var token = bar.arrive()._token;
            while (!CudaCalls.__mbarrier_test_wait(ref CudaCalls.barrier_native_handle(ref bar), token))
            {
            }
        });

        Assert.Equal("The other thread's error.", error.Message);
    }

    [Fact]
    public async Task AThreadThatSpinsOnAnAtomicLoadEndsWithTheLaunch()
    {
        var flag = new int[1];
        var error = await Fails(2, () =>
        {
            if (CudaCalls.threadIdx.x == 1)
            {
                throw new InvalidOperationException("The other thread's error.");
            }

            var addresses = ct.add(ct.make_ptr<int>(flag), new tile<int, shape<_1>>([0]));
            while (ct.atomic_load(addresses, memory_order.acquire)[0] == 0)
            {
            }
        });

        Assert.Equal("The other thread's error.", error.Message);
    }

    [Fact]
    public async Task AThreadThatSpinsOnABuiltInAtomicLoadEndsWithTheLaunch()
    {
        var flag = new int[1];
        var error = await Fails(2, () =>
        {
            if (CudaCalls.threadIdx.x == 1)
            {
                throw new InvalidOperationException("The other thread's error.");
            }

            while (CudaCalls.__nv_atomic_load_n(ref flag[0], CudaCalls.__NV_ATOMIC_RELAXED) == 0)
            {
            }
        });

        Assert.Equal("The other thread's error.", error.Message);
    }

    [Fact]
    public async Task AThreadThatMissesOftenIsNoDeadlockWhileAnotherStillWorks()
    {
        var arrived = 0;
        await Ends(2, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            if (CudaCalls.threadIdx.x == 0)
            {
                Thread.Sleep(200);
                _ = bar.arrive();
            }
            else
            {
                var token = bar.arrive()._token;
                while (!CudaCalls.__mbarrier_try_wait(ref CudaCalls.barrier_native_handle(ref bar), token, 0))
                {
                }
            }

            _ = Interlocked.Increment(ref arrived);
        });

        Assert.Equal(2, arrived);
    }

    [Fact]
    public async Task AReleaseWakesAThreadOfAnotherBlockAndOneOutsideTheLaunch()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_system);
        var outside = Task.Run(semaphore.acquire);
        await Ends(1, () =>
        {
            Thread.Sleep(20);
            semaphore.release(1);
        });
        await outside.WaitAsync(TimeSpan.FromSeconds(30));

        var inside = Ends(1, semaphore.acquire);
        await Task.Delay(20);
        semaphore.release();
        await inside;
        Assert.False(semaphore.try_acquire());
    }

    [Theory]
    [InlineData(cuda_thread_scope.thread_scope_system)]
    [InlineData(cuda_thread_scope.thread_scope_device)]
    public async Task ALaunchWaitsForASemaphoreThatTheHostReleases(cuda_thread_scope scope)
    {
        var semaphore = new CudaCountingSemaphore(scope);
        var passed = 0;
        var launch = Ends(2, () =>
        {
            semaphore.acquire();
            CudaCalls.__syncthreads();
            _ = Interlocked.Increment(ref passed);
        });
        await Task.Delay(100);
        Assert.False(launch.IsCompleted);

        semaphore.release(2);
        await launch;
        Assert.Equal(2, passed);
    }

    [Fact]
    public async Task LanesThatCallCoalescedThreadsDontWaitForOneThatSpins()
    {
        var sizes = new uint[2];
        await Ends(2, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            var lane = CudaCalls.threadIdx.x;
            if (lane == 0)
            {
                var token = bar.arrive()._token;
                while (!CudaCalls.__mbarrier_try_wait(ref CudaCalls.barrier_native_handle(ref bar), token, 0))
                {
                }
            }
            else
            {
                sizes[lane] = CudaCalls.coalesced_threads().size();
                _ = bar.arrive();
            }
        });

        Assert.Equal([0u, 1u], sizes);
    }

    [Theory]
    [InlineData("try_acquire")]
    [InlineData("try_acquire_for")]
    [InlineData("__mbarrier_test_wait")]
    [InlineData("__mbarrier_test_wait_parity")]
    public async Task LanesThatCallCoalescedThreadsDontWaitForOneThatPolls(string call)
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var size = 0u;
        await Ends(2, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            if (CudaCalls.threadIdx.x == 0)
            {
                var token = bar.arrive()._token;
                ref var native = ref CudaCalls.barrier_native_handle(ref bar);
                var got = false;
                while (!got)
                {
                    got = call switch
                    {
                        "try_acquire" => semaphore.try_acquire(),
                        "try_acquire_for" => semaphore.try_acquire_for(TimeSpan.FromMilliseconds(1)),
                        "__mbarrier_test_wait" => CudaCalls.__mbarrier_test_wait(ref native, token),
                        _ => CudaCalls.__mbarrier_test_wait_parity(ref native, false),
                    };
                }
            }
            else
            {
                size = CudaCalls.coalesced_threads().size();
                semaphore.release();
                _ = bar.arrive();
            }
        });

        Assert.Equal(1u, size);
    }

    [Fact]
    public async Task AThreadThatGivesUpAfterManyFailedTriesEndsItsLaunch()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var tries = 0;
        await Ends(1, () =>
        {
            while (tries < 5000 && !semaphore.try_acquire())
            {
                tries++;
            }
        });

        Assert.Equal(5000, tries);
    }

    [Theory]
    [InlineData(cuda_thread_scope.thread_scope_block)]
    [InlineData(cuda_thread_scope.thread_scope_device)]
    [InlineData(cuda_thread_scope.thread_scope_system)]
    public async Task LanesThatCallCoalescedThreadsDontWaitForOneInAcquire(cuda_thread_scope scope)
    {
        var semaphore = new CudaCountingSemaphore(scope);
        var size = 0u;
        await Ends(2, () =>
        {
            if (CudaCalls.threadIdx.x == 0)
            {
                semaphore.acquire();
            }
            else
            {
                Thread.Sleep(50);
                size = CudaCalls.coalesced_threads().size();
                semaphore.release();
            }
        });

        Assert.Equal(1u, size);
    }

    [Fact]
    public async Task ATimedAcquireGetsWhatALaneReleasesAfterCoalescedThreads()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var acquired = false;
        await Ends(2, () =>
        {
            if (CudaCalls.threadIdx.x == 0)
            {
                acquired = semaphore.try_acquire_for(TimeSpan.FromSeconds(50));
            }
            else
            {
                Thread.Sleep(50);
                _ = CudaCalls.coalesced_threads();
                semaphore.release();
            }
        });

        Assert.True(acquired);
    }

    [Fact]
    public async Task LanesThatCallCoalescedThreadsWaitNeitherForAcquireNorForASpin()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_device);
        var size = 0u;
        await Ends(3, () =>
        {
            ref var bar = ref Barrier(expected: 2);
            switch (CudaCalls.threadIdx.x)
            {
                case 0:
                    semaphore.acquire();
                    break;
                case 1:
                    var token = bar.arrive()._token;
                    while (!CudaCalls.__mbarrier_try_wait(ref CudaCalls.barrier_native_handle(ref bar), token, 0))
                    {
                    }

                    break;
                default:
                    size = CudaCalls.coalesced_threads().size();
                    _ = bar.arrive();
                    semaphore.release();
                    break;
            }
        });

        Assert.Equal(1u, size);
    }

    [Fact]
    public async Task ATimedAcquireThatNobodyAnswersEndsAndIsNoDeadlock()
    {
        var semaphore = new CudaCountingSemaphore(cuda_thread_scope.thread_scope_block);
        var acquired = true;
        await Ends(2, () =>
        {
            if (CudaCalls.threadIdx.x == 0)
            {
                acquired = semaphore.try_acquire_for(TimeSpan.FromMilliseconds(100));
            }

            CudaCalls.__syncthreads();
        });

        Assert.False(acquired);
    }

    private static ref CudaBarrier Barrier(long expected)
    {
        ref var bar = ref CudaCalls.shared<CudaBarrier>("bar");
        if (CudaCalls.threadIdx.x == 0)
        {
            CudaCalls.init(ref bar, expected);
        }

        CudaCalls.__syncthreads();
        return ref bar;
    }

    private static Task<InvalidOperationException> Fails(uint threads, Action kernel) =>
        Assert.ThrowsAsync<InvalidOperationException>(() => Ends(threads, kernel));

    private static Task Ends(uint threads, Action kernel) =>
        Task.Run(() => CudaCalls.launch(1, threads, kernel)).WaitAsync(TimeSpan.FromSeconds(60));
}
