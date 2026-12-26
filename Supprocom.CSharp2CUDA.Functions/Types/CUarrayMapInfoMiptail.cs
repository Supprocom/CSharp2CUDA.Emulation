using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Mip-tail arm of <see cref="CUarrayMapInfoSubresource"/>.</summary>
/// <remarks>
/// <para>Result: exact field names matching CUDA's <c>CUarrayMapInfo::subresource.miptail</c>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarrayMapInfo</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public record struct CUarrayMapInfoMiptail
{
    /// <summary>Layer index (0 for a single combined mip tail).</summary>
    public uint layer;

    /// <summary>Byte offset into the mip tail.</summary>
    public ulong offset;

    /// <summary>Byte size of the mip-tail mapping.</summary>
    public ulong size;
}
