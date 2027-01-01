namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marks a parameter that CUDA C++ takes as a template argument. The value has to be a compile-time constant.</summary>
[AttributeUsage(AttributeTargets.Parameter)]
internal sealed class CudaTemplateArgumentAttribute : Attribute;
