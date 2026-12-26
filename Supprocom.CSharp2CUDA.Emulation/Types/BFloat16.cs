using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's __nv_bfloat16: a 16-bit brain floating-point value (1 sign, 8 exponent, 7 fraction bits).</summary>
/// <remarks>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Math API, "Bfloat16 Precision Types and Intrinsics".</para>
/// </remarks>
[CudaName("__nv_bfloat16")]
[StructLayout(LayoutKind.Sequential)]
public readonly record struct BFloat16
{
    private const int FloatToBFloat16Shift = sizeof(ushort) * 8;
    private const uint RoundBias = (1u << (FloatToBFloat16Shift - 1)) - 1u;
    private const ushort CanonicalNanBits = 0x7FC0;

    internal BFloat16(ushort bits) => Bits = bits;

    internal ushort Bits { get; }

    internal static BFloat16 FromSingle(float value)
    {
        if (float.IsNaN(value))
        {
            return new BFloat16(CanonicalNanBits);
        }

        var bits = BitConverter.SingleToUInt32Bits(value);
        var rounding = RoundBias + ((bits >> FloatToBFloat16Shift) & 1u);
        return new BFloat16((ushort)((bits + rounding) >> FloatToBFloat16Shift));
    }

    internal float ToSingle() => BitConverter.UInt32BitsToSingle((uint)Bits << FloatToBFloat16Shift);
}
