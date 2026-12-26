namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>
    /// Formats text with CUDA/C <c>printf</c> rules using culture-independent formatting and writes it to the
    /// launch's buffered output stream (flushed when the launch ends) or directly to <see cref="Console.Out"/>
    /// outside a launch.
    /// </summary>
    /// <param name="format">The C format string, or <see langword="null"/> to print nothing and return <c>-1</c>.</param>
    /// <param name="args">Arguments for the format specifiers; at most 32 are processed. Passing <see langword="null"/> counts as one <see langword="null"/> argument.</param>
    /// <returns>The number of arguments supplied, capped at 32, or <c>-1</c> if <paramref name="format"/> is <see langword="null"/>.</returns>
    /// <remarks>
    /// <para>
    /// Formatting follows C/glibc rules independent of <see cref="System.Globalization.CultureInfo.CurrentCulture"/>.
    /// Specifiers beyond the 32nd argument or without a remaining argument are printed literally. Every call's text
    /// is kept intact in call order and flushed to the <see cref="Console.Out"/> captured at outer <c>launch</c>
    /// entry, including when the launch ends with an exception. All output is retained without circular truncation.
    /// </para>
    /// <para>Result: exact glibc-formatted text for supported specifiers; NaN sign is unspecified; circular 1 MiB overflow drop is not modelled.</para>
    /// <para>Source: CUDA Programming Guide 13.5, C++ Language Extensions, "Formatted Output"; ISO C11 §7.21.6.1.</para>
    /// </remarks>
    [CudaName("printf")]
    public static int printf(string? format, params object?[]? args)
    {
        if (format is null)
        {
            return -1;
        }

        ReadOnlySpan<object?> effectiveArgs = args is null ? [null] : args;
        var text = PrintfFormatter.Format(format, effectiveArgs);
        DeviceRuntime.WritePrintf(text);
        return effectiveArgs.Length > PrintfFormatter.MaxArguments
            ? PrintfFormatter.MaxArguments
            : effectiveArgs.Length;
    }
}
