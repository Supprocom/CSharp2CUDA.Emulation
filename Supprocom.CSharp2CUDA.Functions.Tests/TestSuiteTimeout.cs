using System.Globalization;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// Enforces an unconditional 30-minute hard wall-clock limit on every run of the test suite.
/// </summary>
internal static class TestSuiteTimeout
{
    private const int HardLimitMinutes = 30;

    private static readonly Timer Watchdog = new(
        OnTimeout,
        state: null,
        TimeSpan.FromMinutes(HardLimitMinutes),
        Timeout.InfiniteTimeSpan);

    [ModuleInitializer]
    internal static void Start()
    {
        GC.KeepAlive(Watchdog);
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
