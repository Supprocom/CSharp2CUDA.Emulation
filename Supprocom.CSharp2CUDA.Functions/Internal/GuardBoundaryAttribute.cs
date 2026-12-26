namespace UnnecessaryGuardGuard;

/// <summary>
/// Marks a boundary method that converts untyped external input into typed values with explicit validation.
/// </summary>
[AttributeUsage(AttributeTargets.Method | AttributeTargets.Constructor)]
internal sealed class GuardBoundaryAttribute : Attribute
{
}
