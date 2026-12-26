using System.Globalization;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Invokes cooperative-group <c>size()</c> and <c>sync()</c> members without creating a
/// compile-time dependency on cooperative group structs defined in sibling patches.
/// </summary>
internal static class PipelineGroupOps
{
    internal static int GetSize<TGroup>(TGroup group)
        where TGroup : struct
    {
        var method = typeof(TGroup).GetMethod("size", Type.EmptyTypes)
            ?? throw new InvalidOperationException($"Group type {typeof(TGroup)} does not define a size() method.");
        var result = method.Invoke(group, parameters: null)
            ?? throw new InvalidOperationException($"Group type {typeof(TGroup)}.size() returned null.");
        return checked((int)Convert.ToUInt64(result, CultureInfo.InvariantCulture));
    }

    internal static void Sync<TGroup>(TGroup group)
        where TGroup : struct
    {
        var method = typeof(TGroup).GetMethod("sync", Type.EmptyTypes)
            ?? throw new InvalidOperationException($"Group type {typeof(TGroup)} does not define a sync() method.");
        _ = method.Invoke(group, parameters: null);
    }
}
