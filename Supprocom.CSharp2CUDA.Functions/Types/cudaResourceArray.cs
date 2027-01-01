using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Array arm of <see cref="cudaResourceDesc.res"/>.</summary>
/// <remarks>
/// <para>Result: exact field name matching CUDA's <c>cudaResourceDesc::res.array</c>.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaResourceDesc</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaResourceArray
{
    /// <summary>The CUDA array handle.</summary>
    public cudaArray_t array;
}
