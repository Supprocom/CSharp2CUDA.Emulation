using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Container holding the subresource arms of <see cref="CUarrayMapInfo.subresource"/> without union overlap.</summary>
/// <remarks>
/// <para>Result: exposes <c>sparseLevel</c> and <c>miptail</c> matching CUDA's <c>CUarrayMapInfo::subresource</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarrayMapInfo</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public record struct CUarrayMapInfoSubresource
{
    /// <summary>Subresource region parameters for a sparse level.</summary>
    public CUarrayMapInfoSparseLevel sparseLevel;

    /// <summary>Subresource parameters for a mip tail.</summary>
    public CUarrayMapInfoMiptail miptail;
}
