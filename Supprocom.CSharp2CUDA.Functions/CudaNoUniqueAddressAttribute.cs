namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Marks a struct field with C++20's <c>[[no_unique_address]]</c> attribute.</summary>
/// <remarks>
/// <para>Result: exact for empty-struct fields when queried through <see cref="CudaCalls.@sizeof{T}"/>.</para>
/// <para>Source: C++20 standard, [dcl.attr.nouniqueaddr].</para>
/// </remarks>
[CudaName("no_unique_address")]
[AttributeUsage(AttributeTargets.Field)]
public sealed class CudaNoUniqueAddressAttribute : Attribute;
