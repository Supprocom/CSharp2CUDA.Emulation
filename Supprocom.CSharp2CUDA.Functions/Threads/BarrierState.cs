namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What an initialized <see cref="__mbarrier_t"/> counts. Everything is changed under the runtime lock.</summary>
internal sealed class BarrierState(uint expected, Action? completion)
{
    private ulong _phase;

    /// <summary>Gets the number of completed phases. It may be read without the lock.</summary>
    public ulong Phase => Volatile.Read(ref _phase);

    public uint Expected { get; set; } = expected;

    public uint Pending { get; set; } = expected;

    /// <summary>Gets or sets the transaction bytes that the current phase still waits for.</summary>
    public long OpenBytes { get; set; }

    public Action? Completion { get; } = completion;

    /// <summary>Gets or sets whether the completion function of the current phase runs.</summary>
    public bool Completing { get; set; }

    public bool Invalid { get; set; }

    public bool IsPhaseComplete => Pending == 0 && OpenBytes == 0;

    public void StartNextPhase()
    {
        Pending = Expected;
        OpenBytes = 0;
        Completing = false;
        Volatile.Write(ref _phase, _phase + 1);
    }
}
