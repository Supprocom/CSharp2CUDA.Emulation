using System.Globalization;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// Ends every run of the test suite at 30 minutes, and says at 15 minutes that the tests should get faster.
/// </summary>
internal static class TestSuiteTimeout
{
    private const int
        HardLimitMinutes = 30,
        SlowMinutes = 15;

    private static readonly Timer Watchdog = new(
        OnTimeout,
        state: null,
        TimeSpan.FromMinutes(HardLimitMinutes),
        Timeout.InfiniteTimeSpan);

    private static readonly Timer Reminder = new(
        static _ => Console.Error.WriteLine(string.Create(
            CultureInfo.InvariantCulture,
            $"NOTE: This test run takes longer than {SlowMinutes} minutes. Make the tests faster in the next patch that isn't urgent.")),
        state: null,
        TimeSpan.FromMinutes(SlowMinutes),
        Timeout.InfiniteTimeSpan);

    [ModuleInitializer]
    internal static void Start()
    {
        GC.KeepAlive(Watchdog);
        GC.KeepAlive(Reminder);
    }

    private static void OnTimeout(object? state)
    {
        _ = state;
        GC.KeepAlive(Watchdog);
        var message = string.Create(
            CultureInfo.InvariantCulture,
            $"CRITICAL ERROR: Test suite exceeded the {HardLimitMinutes}-minute hard limit ({HardLimitMinutes * 60} s). Aborting test run.");
        Console.Error.WriteLine(message);
        Console.Error.Flush();
        Environment.Exit(1);
    }
}
