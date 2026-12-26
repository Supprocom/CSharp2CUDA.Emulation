using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Opaque 64-bit handle for a CUDA event scoped to the grid that created it.</summary>
/// <remarks>
/// <para>Result: exact 8-byte value type compared by handle value.</para>
/// <para>Source: CUDA Runtime API 13.5, "Event Management", <c>cudaEvent_t</c>.</para>
/// </remarks>
[CudaName("cudaEvent_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct cudaEvent_t
{
    private readonly ulong _handle;

    internal cudaEvent_t(ulong handle) => _handle = handle;

    internal ulong Handle => _handle;
}
