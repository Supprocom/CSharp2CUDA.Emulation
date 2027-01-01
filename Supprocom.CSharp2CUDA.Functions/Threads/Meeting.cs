namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>One call that threads of a block wait in until everybody it needs has arrived.</summary>
internal class Meeting(string call, EndsBy endsBy = EndsBy.Launch)
{
    /// <summary>Gets the CUDA name of the call.</summary>
    public string Call { get; } = call;

    /// <summary>Gets what can end the wait.</summary>
    public EndsBy EndsBy { get; } = endsBy;

    /// <summary>Gets the threads that have arrived.</summary>
    public List<CudaThread> Arrived { get; } = [];
}
