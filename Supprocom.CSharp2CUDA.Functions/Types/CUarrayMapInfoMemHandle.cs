using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Memory handle container matching CUDA's <c>CUarrayMapInfo::memHandle</c> union.</summary>
/// <remarks>
/// <para>Result: exact field name; ignored by <see cref="CudaCalls.cuMemMapArrayAsync"/>.</para>
/// <para>Source: CUDA Driver API, "Data types used by CUDA Driver", <c>CUarrayMapInfo</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public record struct CUarrayMapInfoMemHandle
{
    /// <summary>Generic allocation handle (ignored).</summary>
    public ulong memHandle;
}
