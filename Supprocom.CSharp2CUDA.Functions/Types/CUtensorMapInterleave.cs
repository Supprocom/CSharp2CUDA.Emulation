namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Driver API <c>CUtensorMapInterleave</c> interleave layout options for TMA tensor descriptors.</summary>
/// <remarks>
/// <para>Result: exact interleave mode set covering PTX ISA 9.5 §5.5.6 (<c>NDHWC</c>, <c>NC/8DHWC8</c>, <c>NC/16HWC16</c>).</para>
/// <para>Source: CUDA Driver API, <c>CUtensorMapInterleave_enum</c>; PTX ISA 9.5 §5.5.6 (R3 #36).</para>
/// </remarks>
[CudaName("CUtensorMapInterleave")]
public enum CUtensorMapInterleave
{
    /// <summary>No interleaving (<c>NDHWC</c>).</summary>
    [CudaName("CU_TENSOR_MAP_INTERLEAVE_NONE")]
    CU_TENSOR_MAP_INTERLEAVE_NONE = 0,

    /// <summary>16-byte channel interleave slices (e.g., <c>NC/8DHWC8</c> for 2-byte elements).</summary>
    [CudaName("CU_TENSOR_MAP_INTERLEAVE_16B")]
    CU_TENSOR_MAP_INTERLEAVE_16B = 1,

    /// <summary>32-byte channel interleave slices (e.g., <c>NC/16HWC16</c> for 2-byte elements).</summary>
    [CudaName("CU_TENSOR_MAP_INTERLEAVE_32B")]
    CU_TENSOR_MAP_INTERLEAVE_32B = 2,
}
