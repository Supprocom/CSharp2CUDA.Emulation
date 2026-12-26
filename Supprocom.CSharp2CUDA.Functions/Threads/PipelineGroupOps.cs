namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Invokes cooperative-group <c>size()</c> and <c>sync()</c> through <see cref="ICooperativeGroup"/>
/// without runtime reflection.
/// </summary>
internal static class PipelineGroupOps
{
    internal static int GetSize<TGroup>(TGroup group)
        where TGroup : struct =>
        group is ICooperativeGroup typed
            ? typed.GroupSize
            : throw new NotSupportedException($"Group type {typeof(TGroup)} does not implement {nameof(ICooperativeGroup)}.");

    internal static void Sync<TGroup>(TGroup group)
        where TGroup : struct
    {
        if (group is ICooperativeGroup typed)
        {
            typed.GroupSync();
            return;
        }

        throw new NotSupportedException($"Group type {typeof(TGroup)} does not implement {nameof(ICooperativeGroup)}.");
    }
}
