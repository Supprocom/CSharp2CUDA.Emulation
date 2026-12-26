using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Opaque handle for a CUDA stream. <see langword="default"/> represents the default stream (0).</summary>
/// <remarks>
/// <para>Result: exact 8-byte value type compared by handle value.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaStream_t</c>.</para>
/// </remarks>
[CudaName("cudaStream_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct cudaStream_t
{
    private readonly ulong _handle;

    internal cudaStream_t(ulong handle) => _handle = handle;

    internal ulong Handle => _handle;
}
