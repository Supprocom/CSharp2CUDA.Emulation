using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Container holding the resource handle arms of <see cref="CUarrayMapInfo.resource"/> without union overlap.</summary>
/// <remarks>
/// <para>Result: exposes <c>mipmap</c> and <c>array</c> matching CUDA's <c>CUarrayMapInfo::resource</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarrayMapInfo</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public record struct CUarrayMapInfoResource
{
    /// <summary>CUDA mipmapped array handle.</summary>
    public cudaMipmappedArray_t mipmap;

    /// <summary>CUDA array handle.</summary>
    public cudaArray_t array;
}
