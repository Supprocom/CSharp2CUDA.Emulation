namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marks a struct with CUDA's <c>__align__(bytes)</c> minimum alignment requirement.</summary>
/// <param name="bytes">The minimum alignment in bytes.</param>
/// <remarks>
/// <para>Result: metadata marker for CUDA layout; honored by <c>is_layout_compatible</c>.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "__align__".</para>
/// </remarks>
[CudaName("__align__")]
[AttributeUsage(AttributeTargets.Struct)]
public sealed class CudaAlignAttribute(int bytes) : Attribute
{
    /// <summary>Gets the minimum alignment in bytes.</summary>
    public int Bytes { get; } = bytes;
}
