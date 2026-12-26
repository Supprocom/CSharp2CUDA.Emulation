namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::aligned_size_t&lt;N&gt;</c>: a compile-time alignment paired with a multiple byte size.</summary>
/// <remarks>
/// <para>Result: exact; throws <see cref="ArgumentException"/> if <paramref name="align"/> is not a power of two or <paramref name="size"/> is not a multiple of <paramref name="align"/>.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::aligned_size_t</c>.</para>
/// </remarks>
[CudaName("cuda::aligned_size_t")]
public readonly record struct aligned_size_t([CudaTemplateArgument] nuint align, nuint size)
{
    /// <summary>Gets the alignment in bytes (a non-zero power of two).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::aligned_size_t::align</c>.</para>
    /// </remarks>
    [CudaName("align")]
    public nuint align { get; init; } = ValidateAlign(align);

    /// <summary>Gets the byte size (a multiple of <see cref="align"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::aligned_size_t::value</c>.</para>
    /// </remarks>
    [CudaName("size")]
    public nuint size { get; init; } = ValidateSize(align, size);

    private static nuint ValidateAlign(nuint value) =>
        value != 0 && (value & (value - 1)) == 0
            ? value
            : throw new ArgumentException($"Alignment must be a non-zero power of two, got {value}.", nameof(value));

    private static nuint ValidateSize(nuint alignment, nuint value) =>
        value % alignment == 0
            ? value
            : throw new ArgumentException($"Size {value} must be a multiple of alignment {alignment}.", nameof(value));
}
