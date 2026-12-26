namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Declares CUDA's <c>__cluster_dims__</c> attribute on a kernel entry point.</summary>
/// <remarks>
/// <para>
/// The parameterless constructor represents <c>__cluster_dims__()</c> (cluster dimensions supplied at launch).
/// Otherwise <see cref="X"/>, <see cref="Y"/>, and <see cref="Z"/> hold the required cluster dimensions.
/// </para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Execution Configuration" / "__cluster_dims__".</para>
/// </remarks>
[CudaName("__cluster_dims__")]
[AttributeUsage(AttributeTargets.Method)]
public sealed class ClusterDimsAttribute : Attribute
{
    /// <summary>Creates an attribute indicating <c>__cluster_dims__()</c> with no fixed dimensions.</summary>
    public ClusterDimsAttribute()
    {
    }

    /// <summary>Creates an attribute specifying a 1D cluster size (<paramref name="x"/>, 1, 1).</summary>
    /// <param name="x">The cluster size along X.</param>
    public ClusterDimsAttribute(uint x)
        : this(x, 1, 1)
    {
    }

    /// <summary>Creates an attribute specifying a 2D cluster size (<paramref name="x"/>, <paramref name="y"/>, 1).</summary>
    /// <param name="x">The cluster size along X.</param>
    /// <param name="y">The cluster size along Y.</param>
    public ClusterDimsAttribute(uint x, uint y)
        : this(x, y, 1)
    {
    }

    /// <summary>Creates an attribute specifying the cluster dimensions.</summary>
    /// <param name="x">The cluster size along X.</param>
    /// <param name="y">The cluster size along Y.</param>
    /// <param name="z">The cluster size along Z.</param>
    public ClusterDimsAttribute(uint x, uint y, uint z)
    {
        X = x;
        Y = y;
        Z = z;
    }

    /// <summary>Gets the cluster size along X, or 0 when no fixed dimensions were specified.</summary>
    public uint X { get; }

    /// <summary>Gets the cluster size along Y, or 0 when no fixed dimensions were specified.</summary>
    public uint Y { get; }

    /// <summary>Gets the cluster size along Z, or 0 when no fixed dimensions were specified.</summary>
    public uint Z { get; }
}
