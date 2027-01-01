namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marks a struct field with C++20's <c>[[no_unique_address]]</c> attribute.</summary>
/// <remarks>
/// <para>Result: metadata marker for empty-struct fields; honored by <c>is_layout_compatible</c>.</para>
/// <para>Source: C++20 standard, [dcl.attr.nouniqueaddr].</para>
/// </remarks>
[CudaName("no_unique_address")]
[AttributeUsage(AttributeTargets.Field)]
public sealed class CudaNoUniqueAddressAttribute : Attribute;
