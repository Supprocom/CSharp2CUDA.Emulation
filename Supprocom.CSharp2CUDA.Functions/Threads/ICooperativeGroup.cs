namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Typed internal contract for cooperative group structs consumed by <c>cuda::make_pipeline</c>,
/// avoiding runtime reflection.
/// </summary>
internal interface ICooperativeGroup
{
    int GroupSize { get; }

    void GroupSync();
}
