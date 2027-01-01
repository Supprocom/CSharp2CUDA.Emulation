namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What can end a wait, which decides whether it can be part of a deadlock.</summary>
internal enum EndsBy
{
    /// <summary>Only the launch's own threads. If all of them wait like this, it's a deadlock.</summary>
    Launch,

    /// <summary>
    /// Also the host or another launch, for a wait without a limit; or the caller itself, which may stop trying after
    /// a call that came back empty-handed. It's never part of a deadlock.
    /// </summary>
    Outside,

    /// <summary>A time limit, after which the thread counts a miss. It waits again, or does something else.</summary>
    Miss,
}
