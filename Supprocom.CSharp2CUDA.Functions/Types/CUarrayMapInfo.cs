using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Describes a sparse array or mipmapped array mapping operation for <see cref="CudaCalls.cuMemMapArrayAsync"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>CUarrayMapInfo</c>; <c>memHandle</c>, <c>offset</c>, and <c>deviceBitMask</c> are ignored.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarrayMapInfo</c>.</para>
/// </remarks>
[CudaName("CUarrayMapInfo")]
[StructLayout(LayoutKind.Sequential)]
public record struct CUarrayMapInfo
{
    /// <summary>Resource kind stored in <see cref="resource"/>.</summary>
    public CUresourcetype resourceType;

    /// <summary>Target array or mipmapped array handle.</summary>
    public CUarrayMapInfoResource resource;

    /// <summary>Subresource kind stored in <see cref="subresource"/>.</summary>
    public CUarraySparseSubresourceType subresourceType;

    /// <summary>Sparse level or mip-tail coordinates and extents.</summary>
    public CUarrayMapInfoSubresource subresource;

    /// <summary>Whether to map or unmap the target region.</summary>
    public CUmemOperationType memOperationType;

    /// <summary>Memory handle kind (ignored).</summary>
    public CUmemHandleType memHandleType;

    /// <summary>Backing memory allocation handle (ignored).</summary>
    public CUarrayMapInfoMemHandle memHandle;

    /// <summary>Byte offset into the backing allocation (ignored).</summary>
    public ulong offset;

    /// <summary>Device ordinal bitmask (ignored).</summary>
    public uint deviceBitMask;

    /// <summary>Operation flags (reserved, ignored).</summary>
    public uint flags;
}
