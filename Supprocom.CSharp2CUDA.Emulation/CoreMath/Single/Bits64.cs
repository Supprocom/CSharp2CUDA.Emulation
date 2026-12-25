namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Single;

/// <summary>A double and its bits, as CORE-MATH's union of the two.</summary>
internal struct Bits64
{
    public ulong Bits { get; set; }

    public double Value
    {
        readonly get => BitConverter.UInt64BitsToDouble(Bits);
        set => Bits = BitConverter.DoubleToUInt64Bits(value);
    }
}
