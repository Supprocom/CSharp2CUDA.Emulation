using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Opaque host handle for a CUDA mipmapped array. <see langword="default"/> represents no mipmapped array.</summary>
/// <remarks>
/// <para>Result: exact 8-byte value type compared by handle value.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaMipmappedArray_t</c>.</para>
/// </remarks>
[CudaName("cudaMipmappedArray_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct cudaMipmappedArray_t
{
    private readonly ulong _handle;

    internal cudaMipmappedArray_t(ulong handle) => _handle = handle;

    internal ulong Handle => _handle;
}
