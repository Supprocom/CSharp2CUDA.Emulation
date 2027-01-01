using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>__mbarrier_token_t</c>: an 8-byte token returned by <c>__mbarrier_arrive*</c>.</summary>
/// <remarks>
/// <para>Result: exact size (8 bytes) and alignment (8 bytes); internal bit layout is opaque.</para>
/// <para>Source: CUDA C++ Programming Guide, asynchronous barrier primitives (<c>&lt;cuda_awbarrier_primitives.h&gt;</c>).</para>
/// </remarks>
[CudaName("__mbarrier_token_t")]
[StructLayout(LayoutKind.Sequential, Size = 8)]
public readonly struct __mbarrier_token_t
{
    internal readonly ulong _bits;

    internal __mbarrier_token_t(ulong bits)
    {
        _bits = bits;
    }
}
