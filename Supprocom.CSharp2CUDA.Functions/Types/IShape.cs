namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marker interface for compile-time CUDA Tile shape types (<c>shape&lt;...&gt;</c>).</summary>
/// <remarks>
/// <para>Result: exact (host type-system representation of <c>cuda::tiles::shape&lt;...&gt;</c>).</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
public interface IShape
{
    /// <summary>Gets the number of dimensions (1..4).</summary>
    int Rank { get; }

    /// <summary>Gets the extent along axis 0.</summary>
    int Dim0 { get; }

    /// <summary>Gets the extent along axis 1 (or 1 when rank &lt; 2).</summary>
    int Dim1 { get; }

    /// <summary>Gets the extent along axis 2 (or 1 when rank &lt; 3).</summary>
    int Dim2 { get; }

    /// <summary>Gets the extent along axis 3 (or 1 when rank &lt; 4).</summary>
    int Dim3 { get; }
}
