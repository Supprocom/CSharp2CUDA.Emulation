namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

/// <summary>What the check of one input found.</summary>
[Flags]
internal enum Verdict
{
    Decided = 0,
    Undecided = 1,
    Wrong = 2,
}
