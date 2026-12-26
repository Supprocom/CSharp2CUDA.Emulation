using System.Globalization;
using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

[Collection("Console")]
public sealed class AssertTests
{
    [Fact]
    public void A1TrueAssertReturnsWithEmptyStderr()
    {
        var stderr = CaptureError(() => launch(1, 4, () => CudaCalls.assert(true)));
        Assert.Equal(string.Empty, stderr);
    }

    [Fact]
    public void A2FalseBooleanAssertThrowsAndWritesFormattedLine()
    {
        InvalidOperationException? thrown = null;
        var stderr = CaptureError(() =>
            thrown = Assert.Throws<InvalidOperationException>(() =>
                launch(1, 4, () => CudaCalls.assert(threadIdx.x != 2))));

        Assert.NotNull(thrown);
        const string expectedPart = "block: [0,0,0], thread: [2,0,0] Assertion `threadIdx.x != 2` failed.";
        Assert.Contains(expectedPart, thrown.Message, StringComparison.Ordinal);
        Assert.Contains(expectedPart, stderr, StringComparison.Ordinal);
    }

    [Fact]
    public void A3ZeroLongAssertThrows()
    {
        InvalidOperationException? thrown = null;
        var stderr = CaptureError(() =>
            thrown = Assert.Throws<InvalidOperationException>(() =>
                launch(1, 4, () => CudaCalls.assert(0))));

        Assert.NotNull(thrown);
        Assert.Contains("Assertion `0` failed.", thrown.Message, StringComparison.Ordinal);
        Assert.Contains("Assertion `0` failed.", stderr, StringComparison.Ordinal);
    }

    [Fact]
    public void A4FalseAssertStopsThreadsWaitingAtSyncthreads()
    {
        InvalidOperationException? thrown = null;
        var stderr = CaptureError(() =>
            thrown = Assert.Throws<InvalidOperationException>(() =>
                launch(1, 4, () =>
                {
                    if (threadIdx.x == 0)
                    {
                        CudaCalls.assert(false);
                    }

                    __syncthreads();
                })));

        Assert.NotNull(thrown);
        Assert.Contains("block: [0,0,0], thread: [0,0,0] Assertion `false` failed.", stderr, StringComparison.Ordinal);

        var completed = 0;
        launch(1, 4, () => Interlocked.Increment(ref completed));
        Assert.Equal(4, completed);
    }

    [Fact]
    public void A5BreakpointWithoutDebuggerReturns() =>
        launch(1, 4, __brkpt);

    [Fact]
    public void A6ProfTriggerAcceptsValidCountersAndRejectsOutOfRange()
    {
        launch(1, 4, () => __prof_trigger(3));
        Assert.Equal("counter", Assert.Throws<ArgumentOutOfRangeException>(() => __prof_trigger(-1)).ParamName);
        Assert.Equal("counter", Assert.Throws<ArgumentOutOfRangeException>(() => __prof_trigger(16)).ParamName);
    }

    [Fact]
    public void MultipleFailingAssertsWriteAllLinesAndThrowFirstLine()
    {
        InvalidOperationException? thrown = null;
        var stderr = CaptureError(() =>
            thrown = Assert.Throws<InvalidOperationException>(() =>
                launch(1, 4, () =>
                {
                    if (threadIdx.x is 1 or 3)
                    {
                        CudaCalls.assert(false);
                    }
                })));

        Assert.NotNull(thrown);
        var lines = stderr.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(line => line.TrimEnd('\r')).ToArray();
        Assert.Equal(2, lines.Length);
        Assert.Equal(lines[0], thrown.Message);
    }

    private static string CaptureError(Action action)
    {
        using var writer = new StringWriter(CultureInfo.InvariantCulture);
        var previous = Console.Error;
        Console.SetError(writer);
        try
        {
            action();
            return writer.ToString();
        }
        finally
        {
            Console.SetError(previous);
        }
    }
}
