using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    // UGG override: UGG7001
    // Why: CUDA Programming Guide defines 16 hardware profiler counters numbered 0 through 15.
    private const int MaxProfilerCounter = 15;

    /// <summary>Checks a boolean assertion and stops the launch if <paramref name="expression"/> is <see langword="false"/>.</summary>
    /// <param name="expression">The condition expected to be <see langword="true"/>.</param>
    /// <param name="expressionText">Captured source text of <paramref name="expression"/>.</param>
    /// <param name="file">Captured caller file path.</param>
    /// <param name="line">Captured caller line number.</param>
    /// <param name="member">Captured caller member name.</param>
    /// <remarks>
    /// <para>
    /// When <paramref name="expression"/> is <see langword="false"/>, writes
    /// <c>&lt;file&gt;:&lt;line&gt;: &lt;member&gt;: block: [x,y,z], thread: [x,y,z] Assertion `&lt;expression&gt;` failed.</c>
    /// to <see cref="Console.Error"/> and aborts the launch by throwing <see cref="InvalidOperationException"/> with
    /// the first failing assertion's line as its message. Subsequent launches still run. No <c>NDEBUG</c> switch applies.
    /// </para>
    /// <para>Result: exact message format and abort semantics.</para>
    /// <para>Source: CUDA Programming Guide 13.5, C++ Language Extensions, "Assertion".</para>
    /// </remarks>
    [CudaName("assert")]
    public static void assert(
        bool expression,
        [CallerArgumentExpression(nameof(expression))] string expressionText = "",
        [CallerFilePath] string file = "",
        [CallerLineNumber] int line = 0,
        [CallerMemberName] string member = "")
    {
        if (!expression)
        {
            FailAssert(expressionText, file, line, member);
        }
    }

    /// <summary>Checks an integer assertion and stops the launch if <paramref name="expression"/> is zero.</summary>
    /// <param name="expression">The condition expected to be non-zero.</param>
    /// <param name="expressionText">Captured source text of <paramref name="expression"/>.</param>
    /// <param name="file">Captured caller file path.</param>
    /// <param name="line">Captured caller line number.</param>
    /// <param name="member">Captured caller member name.</param>
    /// <remarks>
    /// <para>Behaves identically to <see cref="assert(bool, string, string, int, string)"/>, failing when <paramref name="expression"/> equals <c>0</c>.</para>
    /// <para>Result: exact message format and abort semantics.</para>
    /// <para>Source: CUDA Programming Guide 13.5, C++ Language Extensions, "Assertion".</para>
    /// </remarks>
    [CudaName("assert")]
    public static void assert(
        long expression,
        [CallerArgumentExpression(nameof(expression))] string expressionText = "",
        [CallerFilePath] string file = "",
        [CallerLineNumber] int line = 0,
        [CallerMemberName] string member = "")
    {
        if (expression == 0)
        {
            FailAssert(expressionText, file, line, member);
        }
    }

    /// <summary>Suspends execution in an attached debugger; has no effect when no debugger is attached.</summary>
    /// <remarks>
    /// <para>Result: calls <see cref="Debugger.Break"/> only when <see cref="Debugger.IsAttached"/> is <see langword="true"/>.</para>
    /// <para>Source: CUDA Programming Guide 13.5, C++ Language Extensions, "Breakpoint Function".</para>
    /// </remarks>
    [CudaName("__brkpt")]
    public static void __brkpt()
    {
        if (Debugger.IsAttached)
        {
            Debugger.Break();
        }
    }

    /// <summary>Triggers profiler counter <paramref name="counter"/> (0 to 15; counters 8 to 15 are reserved).</summary>
    /// <param name="counter">Hardware profiler counter index from 0 through 15.</param>
    /// <remarks>
    /// <para>
    /// On a device this increments the specified hardware counter per warp for profiler observation only. Here valid
    /// counters (<c>0..15</c>) have no effect, and values outside <c>0..15</c> throw <see cref="ArgumentOutOfRangeException"/>.
    /// </para>
    /// <para>Result: no-op for valid counters 0..15; throws <see cref="ArgumentOutOfRangeException"/> outside that range.</para>
    /// <para>Source: CUDA Programming Guide 13.5, C++ Language Extensions, "Profiler Counter Function".</para>
    /// </remarks>
    [CudaName("__prof_trigger")]
    public static void __prof_trigger(int counter)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(counter);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(counter, MaxProfilerCounter);
    }

    private static void FailAssert(string expressionText, string file, int line, string member)
    {
        var (block, thread) = CudaThread.Running is { } running
            ? (running.Block.BlockIdx, running.ThreadIdx)
            : (default(uint3), default(uint3));
        var message =
            $"{file}:{line}: {member}: block: [{block.x},{block.y},{block.z}], " +
            $"thread: [{thread.x},{thread.y},{thread.z}] Assertion `{expressionText}` failed.";
        var thrownMessage = DeviceRuntime.RecordAssertFailure(message);
        throw new InvalidOperationException(thrownMessage);
    }
}
