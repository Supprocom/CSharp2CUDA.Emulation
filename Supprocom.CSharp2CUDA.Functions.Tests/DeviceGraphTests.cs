using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class DeviceGraphTests
{
    [Fact]
    public void P1ProgrammaticDependentLaunchMakesPrimaryWritesVisible()
    {
        var data = new int[1];
        var output = new int[1];

        launch(1, 1, () =>
        {
            data[0] = 7;
            cudaTriggerProgrammaticLaunchCompletion();
        });

        launch(1, 1, () =>
        {
            cudaGridDependencySynchronize();
            output[0] = data[0];
        });

        Assert.Equal(7, output[0]);
    }

    [Fact]
    public void P2KernelConditionalUpdateIsVisibleToHost()
    {
        var handle = new cudaGraphConditionalHandle(0);
        launch(1, 4, () =>
        {
            if (threadIdx.x == 2)
            {
                cudaGraphSetConditional(handle, 3);
            }
        });

        Assert.Equal(3u, handle.Value);
    }

    [Fact]
    public void P3HandleStartsWithDefaultValue()
    {
        var handle = new cudaGraphConditionalHandle(1);
        Assert.Equal(1u, handle.Value);
    }

    [Fact]
    public void P4DeviceGraphLaunchRunsAfterParentGrid()
    {
        var x = 0;
        var graph = new cudaGraphExec_t(() => x = 1);
        var err = -1;

        launch(1, 1, () =>
        {
            err = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch);
            x = 5;
        });

        Assert.Equal(0, err);
        Assert.Equal(1, x);
    }

    [Fact]
    public void P5ConcurrentSecondLaunchOfSameGraphReturnsInvalidValueAndRunsOnce()
    {
        var runs = 0;
        var graph = new cudaGraphExec_t(() => Interlocked.Increment(ref runs));
        var results = new int[2];

        launch(1, 2, () =>
            results[threadIdx.x] = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch));

        Assert.Equal([0, 1], results.Order().ToArray());
        Assert.Equal(1, runs);
    }

    [Fact]
    public void P6GraphLaunchResetsAssociatedConditionalHandlesToDefault()
    {
        var handle = new cudaGraphConditionalHandle(1);
        var observed = 0u;
        var graph = new cudaGraphExec_t(() => observed = handle.Value, handle);

        launch(1, 1, () =>
        {
            cudaGraphSetConditional(handle, 3);
            _ = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch);
        });

        Assert.Equal(1u, observed);
    }

    [Fact]
    public void GraphLaunchAcceptsAllThreeGraphStreamsAndRejectsRegularStreams()
    {
        var graph = new cudaGraphExec_t(() => { });
        var invalidErr = 0;
        var fafErr = -1;
        var siblingErr = -1;

        launch(1, 1, () =>
        {
            invalidErr = cudaGraphLaunch(graph, default);
            fafErr = cudaGraphLaunch(graph, cudaStreamGraphFireAndForget);
        });
        launch(1, 1, () =>
            siblingErr = cudaGraphLaunch(graph, cudaStreamGraphFireAndForgetAsSibling));

        Assert.Equal(400, invalidErr);
        Assert.Equal(0, fafErr);
        Assert.Equal(0, siblingErr);
    }

    [Fact]
    public void GraphLaunchOutsideAKernelIsRefused()
    {
        var runs = 0;
        var graph = new cudaGraphExec_t(() => runs++);

        Assert.Equal(400, cudaGraphLaunch(graph, cudaStreamGraphTailLaunch));
        launch(1, 1, () => _ = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch));

        Assert.Equal(1, runs);
    }

    [Fact]
    public void GraphQueuedByAKernelThatThrowsCanBeQueuedAgain()
    {
        var runs = 0;
        var graph = new cudaGraphExec_t(() => runs++);
        var first = -1;
        var second = -1;

        Assert.Throws<InvalidOperationException>(() =>
            launch(1, 1, () =>
            {
                first = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch);
                throw new InvalidOperationException("boom");
            }));
        launch(1, 1, () => second = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch));

        Assert.Equal(0, first);
        Assert.Equal(0, second);
        Assert.Equal(1, runs);
    }

    [Fact]
    public void GraphQueuedBehindATailLaunchThatThrowsCanBeQueuedAgain()
    {
        var runs = 0;
        var graph = new cudaGraphExec_t(() => runs++);
        var first = -1;
        var second = -1;

        Assert.Throws<InvalidOperationException>(() =>
            launch(1, 1, () =>
            {
                launch(1, 1, 0, cudaStreamTailLaunch, () => throw new InvalidOperationException("boom"));
                first = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch);
            }));
        launch(1, 1, () => second = cudaGraphLaunch(graph, cudaStreamGraphTailLaunch));

        Assert.Equal(0, first);
        Assert.Equal(0, second);
        Assert.Equal(1, runs);
    }
}
