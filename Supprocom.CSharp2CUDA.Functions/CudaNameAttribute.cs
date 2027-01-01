namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>The CUDA spelling that a use of this member stands for.</summary>
/// <param name="name">The CUDA spelling.</param>
[AttributeUsage(
    AttributeTargets.Method | AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Struct | AttributeTargets.Class | AttributeTargets.Enum,
    Inherited = false)]
internal sealed class CudaNameAttribute(string name) : Attribute
{
    /// <summary>Gets the CUDA spelling.</summary>
    public string Name { get; } = name;
}
