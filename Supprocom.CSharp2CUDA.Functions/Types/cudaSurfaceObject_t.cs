using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Opaque 64-bit device handle for a CUDA surface object. <see langword="default"/> represents no object.</summary>
/// <remarks>
/// <para>Result: exact 8-byte value type compared by handle value.</para>
/// <para>Source: CUDA Runtime API, "Surface Object Management", <c>cudaSurfaceObject_t</c>.</para>
/// </remarks>
[CudaName("cudaSurfaceObject_t")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct cudaSurfaceObject_t
{
    private readonly ulong _handle;

    internal cudaSurfaceObject_t(ulong handle) => _handle = handle;

    internal ulong Handle => _handle;
}
