namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What can end a wait, which decides whether it can be part of a deadlock.</summary>
internal enum EndsBy
{
    /// <summary>Only the launch's own threads. If all of them wait like this, it's a deadlock.</summary>
    Launch,

    /// <summary>Also a time limit, the host or another launch. It's never part of a deadlock.</summary>
    Outside,

    /// <summary>A short time limit, after which the thread counts a miss. It waits again, or does something else.</summary>
    Miss,
}
