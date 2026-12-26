using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>wchar_t</c> on Linux: a 4-byte wide character wrapping <see cref="int"/>.</summary>
/// <remarks>
/// <para>Result: exact (4 bytes on Linux).</para>
/// <para>Source: Itanium C++ ABI / System V AMD64 ABI; C++20 standard, [basic.fundamental].</para>
/// </remarks>
[CudaName("wchar_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct CudaWChar
{
    /// <summary>Creates a wide character value from a 32-bit integer.</summary>
    /// <param name="value">The 32-bit integer value.</param>
    public CudaWChar(int value) => Value = value;

    /// <summary>Gets the underlying 32-bit integer value.</summary>
    public int Value { get; }
}
