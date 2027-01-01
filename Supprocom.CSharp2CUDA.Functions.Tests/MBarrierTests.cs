using System.Runtime.CompilerServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class MBarrierTests
{
    [Fact]
    public void SizeAndMaximumCountMatchSpecification()
    {
        Assert.Equal(8, Unsafe.SizeOf<__mbarrier_t>());
        Assert.Equal(8, Unsafe.SizeOf<__mbarrier_token_t>());
        Assert.Equal(1048575u, CudaCalls.__mbarrier_maximum_count());
    }

    [Fact]
    public void M1InitArriveAndTestWaitMatchReferenceModel()
    {
        var first = true;
        var second = false;
        var priorCounts = new uint[3];

        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
            CudaCalls.__mbarrier_init(ref bar, 3);
            var t0 = CudaCalls.__mbarrier_arrive(ref bar);
            var t1 = CudaCalls.__mbarrier_arrive(ref bar);
            first = CudaCalls.__mbarrier_test_wait(ref bar, t0);
            var t2 = CudaCalls.__mbarrier_arrive(ref bar);
            second = CudaCalls.__mbarrier_test_wait(ref bar, t0);

            priorCounts[0] = CudaCalls.__mbarrier_pending_count(t0);
            priorCounts[1] = CudaCalls.__mbarrier_pending_count(t1);
            priorCounts[2] = CudaCalls.__mbarrier_pending_count(t2);
        });

        Assert.False(first);
        Assert.True(second);
        // R3 #32: __mbarrier_pending_count returns the pending count prior to the arrive-on.
        Assert.Equal(new uint[] { 3, 2, 1 }, priorCounts);
    }

    [Fact]
    public void GuideExampleInitTwoCompletesOnSecondArrive()
    {
        var x = true;
        var y = false;

        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
            CudaCalls.__mbarrier_init(ref bar, 2);
            var token = CudaCalls.__mbarrier_arrive(ref bar);
            x = CudaCalls.__mbarrier_test_wait(ref bar, token);
            _ = CudaCalls.__mbarrier_arrive(ref bar);
            y = CudaCalls.__mbarrier_test_wait(ref bar, token);
        });

        Assert.False(x);
        Assert.True(y);
    }

    [Fact]
    public void M2ArriveAndDropLowersExpectedCountForNextPhase()
    {
        var done = false;
        uint priorAtDrop = 0;

        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
            CudaCalls.__mbarrier_init(ref bar, 4);
            _ = CudaCalls.__mbarrier_arrive(ref bar);
            _ = CudaCalls.__mbarrier_arrive(ref bar);
            _ = CudaCalls.__mbarrier_arrive(ref bar);
            var dropToken = CudaCalls.__mbarrier_arrive_and_drop(ref bar);
            priorAtDrop = CudaCalls.__mbarrier_pending_count(dropToken);

            _ = CudaCalls.__mbarrier_arrive(ref bar);
            _ = CudaCalls.__mbarrier_arrive(ref bar);
            var lastToken = CudaCalls.__mbarrier_arrive(ref bar);
            done = CudaCalls.__mbarrier_test_wait(ref bar, lastToken);
        });

        Assert.Equal(1u, priorAtDrop);
        Assert.True(done);
    }

    [Fact]
    public void M3TestWaitParityChecksPrecedingPhase()
    {
        var before = true;
        var after = false;

        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
            CudaCalls.__mbarrier_init(ref bar, 1);
            before = CudaCalls.__mbarrier_test_wait_parity(ref bar, phase_parity: false);
            _ = CudaCalls.__mbarrier_arrive(ref bar);
            after = CudaCalls.__mbarrier_test_wait_parity(ref bar, phase_parity: false);
        });

        Assert.False(before);
        Assert.True(after);
    }

    [Fact]
    public void M4TryWaitReturnsFalseAfterTimeout()
    {
        var completed = true;

        CudaCalls.launch(1, 1, () =>
        {
            ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
            CudaCalls.__mbarrier_init(ref bar, 2);
            var token = CudaCalls.__mbarrier_arrive(ref bar);
            completed = CudaCalls.__mbarrier_try_wait(ref bar, token, 1000);
        });

        Assert.False(completed);
    }

    [Fact]
    public void M5TokenTwoPhasesBackThrows()
    {
        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                CudaCalls.__mbarrier_init(ref bar, 1);
                var t0 = CudaCalls.__mbarrier_arrive(ref bar);
                _ = CudaCalls.__mbarrier_arrive(ref bar);
                _ = CudaCalls.__mbarrier_test_wait(ref bar, t0);
            }));
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(25_000_000u)]
    public void M6SixtyFourThreadsHundredPhasesHundredRunsSeeAllValues(uint sleep)
    {
        const int threads = 64;
        const int phases = 100;

        for (var run = 0; run < 100; run++)
        {
            var mismatch = false;
            CudaCalls.launch(1, threads, () =>
            {
                var rank = (int)CudaCalls.threadIdx.x;
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                var values = CudaCalls.sharedArray<int>("values", threads * 2);
                if (rank == 0)
                {
                    CudaCalls.__mbarrier_init(ref bar, threads);
                }

                CudaCalls.__syncthreads();
                for (var phase = 1; phase <= phases; phase++)
                {
                    var offset = (phase & 1) * threads;
                    values[offset + rank] = (phase * 1000) + rank;
                    var token = CudaCalls.__mbarrier_arrive(ref bar);
                    while (!CudaCalls.__mbarrier_try_wait(ref bar, token, sleep))
                    {
                    }

                    var expectedBase = phase * 1000;
                    for (var i = 0; i < threads; i++)
                    {
                        if (values[offset + i] != expectedBase + i)
                        {
                            mismatch = true;
                        }
                    }
                }
            });

            Assert.False(mismatch);
        }
    }

    [Fact]
    public void M7SpinningTryWaitDeadlocks()
    {
        var ex = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                CudaCalls.__mbarrier_init(ref bar, 2);
                var token = CudaCalls.__mbarrier_arrive(ref bar);
                while (!CudaCalls.__mbarrier_try_wait(ref bar, token, 1000))
                {
                    Thread.SpinWait(1);
                }
            }));

        Assert.Contains("Deadlock", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void InvalidUsageThrowsInvalidOperationException()
    {
        var stackBarrier = default(__mbarrier_t);
        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () => CudaCalls.__mbarrier_init(ref stackBarrier, 1)));

        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                CudaCalls.__mbarrier_init(ref bar, CudaCalls.__mbarrier_maximum_count() + 1);
            }));

        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                CudaCalls.__mbarrier_init(ref bar, 1);
                CudaCalls.__mbarrier_inval(ref bar);
                _ = CudaCalls.__mbarrier_arrive(ref bar);
            }));

        _ = Assert.Throws<InvalidOperationException>(() =>
            CudaCalls.launch(1, 1, () =>
            {
                ref var bar = ref CudaCalls.shared<__mbarrier_t>("bar");
                _ = CudaCalls.__mbarrier_arrive(ref bar);
            }));
    }
}
