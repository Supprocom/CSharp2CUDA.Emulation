namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marker interface for compile-time power-of-two CUDA Tile dimension types (<c>_1</c> through <c>_4096</c>).</summary>
/// <remarks>
/// <para>Result: exact (host type-system representation of C++ non-type integral template parameters).</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
public interface IDim
{
    /// <summary>Gets the compile-time dimension size.</summary>
    int Value { get; }
}
