using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::device::warp_shuffle_result&lt;T&gt;</c>: the value returned by a warp shuffle and its validity predicate.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle</c>).</para>
/// </remarks>
[CudaName("cuda::device::warp_shuffle_result")]
[StructLayout(LayoutKind.Sequential)]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA defines only the implicit conversion operator to T; adding an alternate name would invent a non-CUDA public member.")]
public record struct warp_shuffle_result<T>
    where T : unmanaged
{
    /// <summary>The value received from the source lane, or the caller's own value when <see cref="pred"/> is <see langword="false"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle</c>).</para>
    /// </remarks>
    [CudaName("data")]
    public T data;

    /// <summary>Whether the computed source lane lay within the caller's shuffle window (<see langword="true"/> for index and xor shuffles).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle</c>); PTX ISA 9.5, <c>shfl.sync</c>.</para>
    /// </remarks>
    [CudaName("pred")]
    public bool pred;

    /// <summary>Implicitly extracts <see cref="data"/> from a shuffle result.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ public documentation (<c>cuda::device::warp_shuffle_result</c>).</para>
    /// </remarks>
    [CudaName("operator T")]
    public static implicit operator T(warp_shuffle_result<T> result) => result.data;
}
