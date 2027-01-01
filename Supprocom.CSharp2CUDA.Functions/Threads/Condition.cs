namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>A wait for something other than the arrival of certain threads, such as a barrier's next phase.</summary>
/// <param name="call">The CUDA name of the call.</param>
/// <param name="ready">Says whether the wait is over, and takes what was waited for. It runs under the runtime lock.</param>
/// <param name="limited">The thread of a wait with a time limit. Such a wait ends by itself and is never part of a deadlock.</param>
internal sealed class Condition(string call, Func<bool> ready, CudaThread? limited) : Meeting(call)
{
    public Func<bool> Ready { get; } = ready;

    public CudaThread? Limited { get; } = limited;
}
