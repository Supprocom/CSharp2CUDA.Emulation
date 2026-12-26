namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA Driver API <c>CUtensorMapDataType</c> element data types for TMA tensor descriptors.</summary>
/// <remarks>
/// <para>Result: exact enum member set matching CUDA Driver API.</para>
/// <para>Source: CUDA Driver API, Tensor Map Object Management, <c>CUtensorMapDataType_enum</c>.</para>
/// </remarks>
[CudaName("CUtensorMapDataType")]
public enum CUtensorMapDataType
{
    /// <summary>Unsigned 8-bit integer (1 byte).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_UINT8")]
    CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0,

    /// <summary>Unsigned 16-bit integer (2 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_UINT16")]
    CU_TENSOR_MAP_DATA_TYPE_UINT16 = 1,

    /// <summary>Unsigned 32-bit integer (4 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_UINT32")]
    CU_TENSOR_MAP_DATA_TYPE_UINT32 = 2,

    /// <summary>Signed 32-bit integer (4 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_INT32")]
    CU_TENSOR_MAP_DATA_TYPE_INT32 = 3,

    /// <summary>Unsigned 64-bit integer (8 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_UINT64")]
    CU_TENSOR_MAP_DATA_TYPE_UINT64 = 4,

    /// <summary>Signed 64-bit integer (8 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_INT64")]
    CU_TENSOR_MAP_DATA_TYPE_INT64 = 5,

    /// <summary>IEEE 754 binary16 floating-point (2 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_FLOAT16")]
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = 6,

    /// <summary>IEEE 754 binary32 floating-point (4 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_FLOAT32")]
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32 = 7,

    /// <summary>IEEE 754 binary64 floating-point (8 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_FLOAT64")]
    CU_TENSOR_MAP_DATA_TYPE_FLOAT64 = 8,

    /// <summary>Brain floating-point 16-bit format (2 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16")]
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9,

    /// <summary>Binary32 floating-point with flush-to-zero (4 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ")]
    CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ = 10,

    /// <summary>TensorFloat-32 format (4 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_TFLOAT32")]
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32 = 11,

    /// <summary>TensorFloat-32 format with flush-to-zero (4 bytes).</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ")]
    CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ = 12,

    /// <summary>Sixteen packed 4-bit unsigned integers aligned to 8 bytes.</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B")]
    CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B = 13,

    /// <summary>Sixteen packed 4-bit unsigned integers aligned to 16 bytes.</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B")]
    CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B = 14,

    /// <summary>Sixteen packed 6-bit unsigned integers aligned to 16 bytes.</summary>
    [CudaName("CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B")]
    CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B = 15,
}
