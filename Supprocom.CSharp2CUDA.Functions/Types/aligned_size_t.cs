using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::aligned_size_t</c>: a byte count paired with a power-of-two alignment guarantee.</summary>
/// <remarks>
/// <para>
/// <c>align</c> must be a power of 2 and <c>size</c> must be a multiple of <c>align</c>; otherwise construction
/// throws <see cref="ArgumentException"/>.
/// </para>
/// <para>Result: exact.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::aligned_size_t</c>.</para>
/// </remarks>
[CudaName("cuda::aligned_size_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct aligned_size_t
{
    /// <summary>Creates a byte count guaranteed to be aligned to <paramref name="align"/> bytes.</summary>
    /// <param name="align">The required power-of-two alignment in bytes.</param>
    /// <param name="size">The byte count, which must be a multiple of <paramref name="align"/>.</param>
    public aligned_size_t([CudaTemplateArgument] nuint align, nuint size)
    {
        if (align == 0 || !BitOperations.IsPow2(align))
        {
            throw new ArgumentException($"Alignment must be a power of 2, not {align}.", nameof(align));
        }

        if (size % align != 0)
        {
            throw new ArgumentException($"Size {size} must be a multiple of alignment {align}.", nameof(size));
        }

        Alignment = align;
        ByteSize = size;
    }

    /// <summary>Gets the required alignment in bytes.</summary>
    internal nuint Alignment { get; }

    /// <summary>Gets the byte count.</summary>
    internal nuint ByteSize { get; }

    /// <summary>Gets the alignment in bytes (a non-zero power of two).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::aligned_size_t::align</c>.</para>
    /// </remarks>
    [CudaName("align")]
    public nuint align => Alignment;

    /// <summary>Gets the byte size (a multiple of <see cref="align"/>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::aligned_size_t::value</c>.</para>
    /// </remarks>
    [CudaName("size")]
    public nuint size => ByteSize;
}
