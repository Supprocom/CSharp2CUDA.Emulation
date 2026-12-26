namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::pipeline_role</c> selecting producer or consumer participation in a partitioned pipeline.</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::pipeline_role</c>.</para>
/// </remarks>
[CudaName("cuda::pipeline_role")]
public enum pipeline_role
{
    /// <summary>Thread acts as a pipeline producer.</summary>
    [CudaName("producer")]
    producer = 0,

    /// <summary>Thread acts as a pipeline consumer.</summary>
    [CudaName("consumer")]
    consumer = 1,
}
