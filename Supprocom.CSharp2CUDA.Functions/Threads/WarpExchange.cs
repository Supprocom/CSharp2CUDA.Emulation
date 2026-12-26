namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>A warp call to which every lane brings a value of <typeparamref name="T"/>.</summary>
internal sealed class WarpExchange<T>(string call, uint mask) : WarpMeeting(call, mask)
    where T : unmanaged
{
    /// <summary>Gets the values by lane. Those of lanes that haven't arrived are zero.</summary>
    public T[] Values { get; } = new T[ThreadBlock.WarpSize];
}
