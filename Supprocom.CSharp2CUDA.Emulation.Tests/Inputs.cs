namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>Edge values and fixed-seed random values for tests of integer and bit functions.</summary>
internal static class Inputs
{
    public static uint[] Edges32 { get; } =
    [
        0, 1, 2, 3, 0x1F, 0x20, 0x21, 0x3F, 0x40, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000,
        0x7FFFFF, 0x800000, 0xFFFFFF, 0x1000000, 0x3FFFFFFF, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFF800000,
        0xFFFFFFFE, 0xFFFFFFFF, 0xAAAAAAAA, 0x55555555, 0x80808080, 0x7F7F7F7F,
    ];

    public static ulong[] Edges64 { get; } =
    [
        .. Edges32.Select(x => (ulong)x),
        .. Edges32.Select(x => (ulong)x << 32),
        .. Edges32.Select(x => (ulong)(int)x),
        0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x8000000000000001,
    ];

    public static uint[] Values32 { get; } = [.. Edges32, .. Random(1, 300).Select(x => (uint)(x >> 32))];

    public static ulong[] Values64 { get; } = [.. Edges64, .. Random(2, 300)];

    /// <summary>SplitMix64: the same sequence on every system for the same seed.</summary>
    public static IEnumerable<ulong> Random(ulong seed, int count)
    {
        for (var i = 0; i < count; i++)
        {
            seed += 0x9E3779B97F4A7C15;
            var z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
            yield return z ^ (z >> 31);
        }
    }
}
