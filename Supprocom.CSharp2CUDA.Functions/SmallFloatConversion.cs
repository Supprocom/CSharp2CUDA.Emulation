using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Exact single-rounding conversion helpers between IEEE 754 binary16/bfloat16, doubles, and integers.</summary>
internal static class SmallFloatConversion
{
    // UGG override: UGG7001
    // Why: these are the fixed bfloat16 bit-format constants (1 sign, 8 exponent, 7 fraction bits); with other values, rounding no longer matches CUDA's __nv_bfloat16.
    internal const ushort
        BFloat16CanonicalNan = 0x7FC0,
        BFloat16SignMask = 0x8000,
        BFloat16OneBits = 0x3F80;

    internal static Half DoubleToHalf(double value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf((ushort)BinaryFormat.Half.Encode(value, mode));

    internal static Half Int64ToHalf(long value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf((ushort)BinaryFormat.Half.Encode(value, mode));

    internal static Half UInt64ToHalf(ulong value, ExactRounding.Mode mode) =>
        BitConverter.UInt16BitsToHalf((ushort)BinaryFormat.Half.Encode(value, mode));

    internal static BFloat16 DoubleToBFloat16(double value, ExactRounding.Mode mode = ExactRounding.Mode.NearestEven) =>
        new((ushort)BinaryFormat.BFloat16.Encode(value, mode));

    internal static BFloat16 Int64ToBFloat16(long value, ExactRounding.Mode mode = ExactRounding.Mode.NearestEven) =>
        new((ushort)BinaryFormat.BFloat16.Encode(value, mode));

    internal static BFloat16 UInt64ToBFloat16(ulong value, ExactRounding.Mode mode = ExactRounding.Mode.NearestEven) =>
        new((ushort)BinaryFormat.BFloat16.Encode(value, mode));

    internal static sbyte ToSByte(double value, ExactRounding.Mode mode) =>
        sbyte.CreateSaturating(RoundToInteger(value, mode));

    internal static byte ToByte(double value, ExactRounding.Mode mode) =>
        byte.CreateSaturating(RoundToInteger(value, mode));

    internal static short ToInt16(double value, ExactRounding.Mode mode) =>
        short.CreateSaturating(RoundToInteger(value, mode));

    internal static ushort ToUInt16(double value, ExactRounding.Mode mode) =>
        ushort.CreateSaturating(RoundToInteger(value, mode));

    internal static int ToInt32(double value, ExactRounding.Mode mode) =>
        int.CreateSaturating(RoundToInteger(value, mode));

    internal static uint ToUInt32(double value, ExactRounding.Mode mode) =>
        uint.CreateSaturating(RoundToInteger(value, mode));

    internal static CLong ToCLongRz(double value) =>
        Unsafe.SizeOf<CLong>() == sizeof(int)
            ? new CLong(ToInt32(value, ExactRounding.Mode.TowardZero))
            : new CLong((nint)CudaCalls.__double2ll_rz(value));

    internal static CULong ToCULongRz(double value) =>
        Unsafe.SizeOf<CULong>() == sizeof(uint)
            ? new CULong(ToUInt32(value, ExactRounding.Mode.TowardZero))
            : new CULong((nuint)CudaCalls.__double2ull_rz(value));

    private static double RoundToInteger(double value, ExactRounding.Mode mode) =>
        mode switch
        {
            ExactRounding.Mode.NearestEven => Math.Round(value, MidpointRounding.ToEven),
            ExactRounding.Mode.Up => Math.Ceiling(value),
            ExactRounding.Mode.Down => Math.Floor(value),
            _ => Math.Truncate(value),
        };
}
