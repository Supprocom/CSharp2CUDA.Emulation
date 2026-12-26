namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Host-created executable graph object launched from device code via <see cref="CudaCalls.cudaGraphLaunch"/>.</summary>
/// <remarks>
/// <para>
/// This library does not provide a host graph builder API; callers supply an <see cref="Action"/> that performs
/// the graph's work and any <see cref="cudaGraphConditionalHandle"/> instances whose defaults should be reapplied
/// before each execution.
/// </para>
/// <para>Result: single-flight device tail launch with default conditional handle reset before execution.</para>
/// <para>Source: CUDA Programming Guide 13.5, "Device Graph Launch"; CUDA Runtime API 13.5, <c>cudaGraphExec_t</c>.</para>
/// </remarks>
[CudaName("cudaGraphExec_t")]
public sealed class cudaGraphExec_t
{
    private readonly Action _graph;
    private readonly cudaGraphConditionalHandle[] _conditions;
    private int _active;

    /// <summary>Creates an executable graph backed by <paramref name="graph"/> and optional conditional handles.</summary>
    /// <param name="graph">The action representing the graph's launches.</param>
    /// <param name="conditions">Conditional handles reset to their default values before each execution.</param>
    /// <remarks>
    /// <para>Result: stores the graph action and a copy of its conditional handles.</para>
    /// <para>Source: CUDA Programming Guide 13.5, "Device Graph Launch".</para>
    /// </remarks>
    public cudaGraphExec_t(Action graph, params cudaGraphConditionalHandle[] conditions)
    {
        _graph = graph;
        _conditions = [.. conditions];
    }

    internal bool TryAcquire() => Interlocked.CompareExchange(ref _active, 1, 0) == 0;

    internal void Release() => Volatile.Write(ref _active, 0);

    internal void Execute()
    {
        try
        {
            foreach (var condition in _conditions)
            {
                condition.ResetToDefault();
            }

            _graph();
        }
        finally
        {
            Release();
        }
    }
}
