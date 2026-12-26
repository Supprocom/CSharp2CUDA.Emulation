namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Error codes returned by device-side CUDA runtime calls.</summary>
/// <remarks>
/// <para>Result: exact numeric values for the subset defined by CUDA's <c>cudaError_t</c>.</para>
/// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime", <c>cudaError_t</c>.</para>
/// </remarks>
[CudaName("cudaError_t")]
public enum cudaError_t
{
    /// <summary>The call completed without error.</summary>
    [CudaName("cudaSuccess")]
    cudaSuccess = 0,

    /// <summary>One or more parameters passed to the call are not within an acceptable range.</summary>
    [CudaName("cudaErrorInvalidValue")]
    cudaErrorInvalidValue = 1,

    /// <summary>The device heap or memory allocation failed due to insufficient space.</summary>
    [CudaName("cudaErrorMemoryAllocation")]
    cudaErrorMemoryAllocation = 2,

    /// <summary>The requested launch configuration exceeds device limits.</summary>
    [CudaName("cudaErrorInvalidConfiguration")]
    cudaErrorInvalidConfiguration = 9,

    /// <summary>A row pitch parameter is smaller than the copy width.</summary>
    [CudaName("cudaErrorInvalidPitchValue")]
    cudaErrorInvalidPitchValue = 12,

    /// <summary>The memory copy direction is not valid for the call.</summary>
    [CudaName("cudaErrorInvalidMemcpyDirection")]
    cudaErrorInvalidMemcpyDirection = 21,

    /// <summary>The supplied device function delegate is invalid or <see langword="null"/>.</summary>
    [CudaName("cudaErrorInvalidDeviceFunction")]
    cudaErrorInvalidDeviceFunction = 98,

    /// <summary>The requested device ordinal is invalid.</summary>
    [CudaName("cudaErrorInvalidDevice")]
    cudaErrorInvalidDevice = 101,

    /// <summary>The requested limit identifier is not supported.</summary>
    [CudaName("cudaErrorUnsupportedLimit")]
    cudaErrorUnsupportedLimit = 215,

    /// <summary>A stream, event, or other resource handle is invalid for the current grid.</summary>
    [CudaName("cudaErrorInvalidResourceHandle")]
    cudaErrorInvalidResourceHandle = 400,

    /// <summary>Previously submitted asynchronous operations have not completed.</summary>
    [CudaName("cudaErrorNotReady")]
    cudaErrorNotReady = 600,

    /// <summary>A launch could not be submitted because the pending launch limit was reached.</summary>
    [CudaName("cudaErrorLaunchOutOfResources")]
    cudaErrorLaunchOutOfResources = 701,

    /// <summary>The requested operation is not supported.</summary>
    [CudaName("cudaErrorNotSupported")]
    cudaErrorNotSupported = 801,

    /// <summary>An unknown internal error occurred.</summary>
    [CudaName("cudaErrorUnknown")]
    cudaErrorUnknown = 999,
}
