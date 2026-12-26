namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>A warp __sync call of the lanes named in a mask.</summary>
internal class WarpMeeting(string call, uint mask) : Meeting(call)
{
    /// <summary>Gets the lanes that the call names.</summary>
    public uint Mask { get; } = mask;

    /// <summary>Gets or sets the lanes that have arrived.</summary>
    public uint Lanes { get; set; }
}
