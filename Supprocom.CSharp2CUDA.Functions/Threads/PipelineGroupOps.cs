namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Invokes cooperative-group <c>size()</c> and <c>sync()</c> through <see cref="ICooperativeGroup"/>
/// without runtime reflection.
/// </summary>
internal static class PipelineGroupOps
{
    internal static int GetSize<TGroup>(TGroup group)
        where TGroup : struct =>
        typeof(ICooperativeGroup).IsAssignableFrom(typeof(TGroup))
            ? ((ICooperativeGroup)group).GroupSize
            : throw new NotSupportedException($"Group type {typeof(TGroup)} does not implement {nameof(ICooperativeGroup)}.");

    internal static void Sync<TGroup>(TGroup group)
        where TGroup : struct
    {
        if (typeof(ICooperativeGroup).IsAssignableFrom(typeof(TGroup)))
        {
            ((ICooperativeGroup)group).GroupSync();
            return;
        }

        throw new NotSupportedException($"Group type {typeof(TGroup)} does not implement {nameof(ICooperativeGroup)}.");
    }
}
