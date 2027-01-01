using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Pitched memory descriptor used by <see cref="CudaCalls.cudaMemcpy3D"/>.</summary>
/// <remarks>
/// <para>Result: exact field layout and names matching CUDA's <c>cudaPitchedPtr</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaPitchedPtr</c>.</para>
/// </remarks>
[CudaName("cudaPitchedPtr")]
[StructLayout(LayoutKind.Sequential)]
public unsafe struct cudaPitchedPtr
{
    /// <summary>Pointer to the allocated memory buffer.</summary>
    public void* ptr;

    /// <summary>Row pitch in bytes.</summary>
    public nuint pitch;

    /// <summary>Logical width of the allocation.</summary>
    public nuint xsize;

    /// <summary>Logical height in rows per slice.</summary>
    public nuint ysize;
}
