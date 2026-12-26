namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marks a method or constructor that CUDA C++ treats as <c>consteval</c>.</summary>
[AttributeUsage(AttributeTargets.Method | AttributeTargets.Constructor)]
public sealed class CudaConstevalAttribute : Attribute;
