namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marks a method or constructor that CUDA C++ treats as <c>consteval</c>.</summary>
[AttributeUsage(AttributeTargets.Method | AttributeTargets.Constructor)]
internal sealed class CudaConstevalAttribute : Attribute;
