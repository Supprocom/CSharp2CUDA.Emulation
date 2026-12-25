namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

/// <summary>A float and its bits, as CORE-MATH's union of the two.</summary>
internal struct Bits32
{
    public uint Bits { get; set; }

    public float Value
    {
        readonly get => BitConverter.UInt32BitsToSingle(Bits);
        set => Bits = BitConverter.SingleToUInt32Bits(value);
    }
}
