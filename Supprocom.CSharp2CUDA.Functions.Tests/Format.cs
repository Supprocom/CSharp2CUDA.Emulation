using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>An IEEE 754 binary format: bits of precision and the exponent range of normal numbers.</summary>
[StructLayout(LayoutKind.Auto)]
internal readonly record struct Format(int Precision, int MinExponent, int MaxExponent)
{
    public static Format Single { get; } = new(24, -126, 127);

    public static Format Double { get; } = new(53, -1022, 1023);
}
