using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::device::lane_mask</c>: a 32-bit bitmask identifying participating lanes in a warp.</summary>
/// <remarks>
/// <para>Default initialization (<c>default(lane_mask)</c> or <c>new lane_mask()</c>) selects every lane of the warp (<c>0xFFFFFFFF</c>), matching <see cref="all"/>.</para>
/// <para>Result: exact.</para>
/// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>).</para>
/// </remarks>
[CudaName("cuda::device::lane_mask")]
[StructLayout(LayoutKind.Sequential, Size = sizeof(uint))]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the constructor and explicit conversion operator; adding alternate names would invent non-CUDA public members.")]
public readonly record struct lane_mask
{
    private readonly uint _excluded;

    /// <summary>Creates a lane mask selecting all 32 lanes (<c>0xFFFFFFFF</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>).</para>
    /// </remarks>
    public lane_mask() => _excluded = 0u;

    /// <summary>Creates a lane mask from the given 32-bit lane bitmask.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>).</para>
    /// </remarks>
    public lane_mask(uint bits) => _excluded = ~bits;

    /// <summary>Returns a lane mask with all 32 lane bits set (<c>0xFFFFFFFF</c>).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>).</para>
    /// </remarks>
    [CudaName("all")]
    public static lane_mask all() => default;

    /// <summary>Extracts the underlying 32-bit lane bitmask.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_match_all</c>).</para>
    /// </remarks>
    [CudaName("operator uint32_t")]
    public static explicit operator uint(lane_mask mask) => ~mask._excluded;
}
