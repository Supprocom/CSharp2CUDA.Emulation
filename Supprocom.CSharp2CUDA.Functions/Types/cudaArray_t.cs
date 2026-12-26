using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Opaque host handle for a CUDA array. <see langword="default"/> represents no array.</summary>
/// <remarks>
/// <para>Result: exact 8-byte value type compared by handle value.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaArray_t</c>.</para>
/// </remarks>
[CudaName("cudaArray_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct cudaArray_t
{
    private readonly ulong _handle;

    internal cudaArray_t(ulong handle) => _handle = handle;

    internal ulong Handle => _handle;
}
