using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Function attributes returned by <see cref="CudaCalls.cudaFuncGetAttributes"/>.</summary>
/// <remarks>
/// <para>
/// Device runtime queries populate <see cref="maxThreadsPerBlock"/> with <c>1024</c> and leave all other fields
/// at <c>0</c>.
/// </para>
/// <para>Result: exact field names matching CUDA's <c>cudaFuncAttributes</c>; values are fixed package defaults.</para>
/// <para>Source: CUDA Runtime API 13.5, "Data types used by CUDA Runtime", <c>cudaFuncAttributes</c>.</para>
/// </remarks>
[CudaName("cudaFuncAttributes")]
[StructLayout(LayoutKind.Sequential)]
public record struct cudaFuncAttributes
{
    /// <summary>Statically allocated shared memory per block in bytes.</summary>
    public nuint sharedSizeBytes;

    /// <summary>Constant memory required by the function in bytes.</summary>
    public nuint constSizeBytes;

    /// <summary>Local memory per thread in bytes.</summary>
    public nuint localSizeBytes;

    /// <summary>Maximum number of threads per block supported for the function.</summary>
    public int maxThreadsPerBlock;

    /// <summary>Number of registers used per thread.</summary>
    public int numRegs;

    /// <summary>PTX virtual architecture version as major * 10 + minor.</summary>
    public int ptxVersion;

    /// <summary>Binary architecture version as major * 10 + minor.</summary>
    public int binaryVersion;

    /// <summary>Non-zero if the function was compiled with cache-at-all-levels enabled.</summary>
    public int cacheModeCA;

    /// <summary>Maximum dynamic shared memory per block in bytes allowed for the function.</summary>
    public int maxDynamicSharedSizeBytes;

    /// <summary>Preferred shared memory to L1 cache carveout percentage.</summary>
    public int preferredShmemCarveout;

    /// <summary>Non-zero if the function requires an explicit cluster dimension at launch.</summary>
    public int clusterDimMustBeSet;

    /// <summary>Required cluster width in blocks, or 0 if unset.</summary>
    public int requiredClusterWidth;

    /// <summary>Required cluster height in blocks, or 0 if unset.</summary>
    public int requiredClusterHeight;

    /// <summary>Required cluster depth in blocks, or 0 if unset.</summary>
    public int requiredClusterDepth;

    /// <summary>Preferred cluster scheduling policy.</summary>
    public int clusterSchedulingPolicyPreference;

    /// <summary>Non-zero if non-portable cluster sizes are permitted for the function.</summary>
    public int nonPortableClusterSizeAllowed;
}
