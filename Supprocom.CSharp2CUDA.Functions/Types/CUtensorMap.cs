using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>CUtensorMap</c>: an opaque 128-byte (<c>.b1024</c>), 64-byte-aligned TMA tensor descriptor.</summary>
/// <remarks>
/// <para>
/// Size is fixed at 128 bytes. Alignment uses <see cref="Alignment{T}"/> of <see cref="Vector512{T}"/> (64 bytes,
/// .NET's maximum SIMD vector alignment); arbitrary stack or array allocations only guarantee the runtime's
/// maximum natural alignment. Internal fields are opaque and updated by <c>cuTensorMapEncodeTiled</c> and
/// <c>tensormap_replace_*</c>.
/// </para>
/// <para>Result: exact size (128 bytes) and 64-byte logical alignment per PTX ISA 9.5 and CUDA Driver API (R3 #37).</para>
/// <para>Source: CUDA Driver API, Tensor Map Object Management; PTX ISA 9.5, <c>tensormap</c> (R3 #37).</para>
/// </remarks>
[CudaName("CUtensorMap")]
[StructLayout(LayoutKind.Explicit, Size = 128)]
public struct CUtensorMap : IEquatable<CUtensorMap>
{
    [FieldOffset(0)]
    private TensorMapFields _fields;

    [FieldOffset(0)]
    private readonly Alignment<Vector512<byte>> _alignment;

    internal ulong GlobalAddress
    {
        readonly get => _fields.GlobalAddress;
        set => _fields.GlobalAddress = value;
    }

    internal byte Rank
    {
        readonly get => _fields.Rank;
        set => _fields.Rank = value;
    }

    internal byte DataType
    {
        readonly get => _fields.DataType;
        set => _fields.DataType = value;
    }

    internal byte Interleave
    {
        readonly get => _fields.Interleave;
        set => _fields.Interleave = value;
    }

    internal byte Swizzle
    {
        readonly get => _fields.Swizzle;
        set => _fields.Swizzle = value;
    }

    internal byte SwizzleAtomicity
    {
        readonly get => _fields.SwizzleAtomicity;
        set => _fields.SwizzleAtomicity = value;
    }

    internal byte L2Promotion
    {
        readonly get => _fields.L2Promotion;
        set => _fields.L2Promotion = value;
    }

    internal byte OobFill
    {
        readonly get => _fields.OobFill;
        set => _fields.OobFill = value;
    }

    internal byte Flags
    {
        readonly get => _fields.Flags;
        set => _fields.Flags = value;
    }

    internal readonly ulong GetGlobalDim(uint ord) =>
        (TensorAxis)ord switch
        {
            TensorAxis.Dim0 => _fields.GlobalDim0,
            TensorAxis.Dim1 => _fields.GlobalDim1,
            TensorAxis.Dim2 => _fields.GlobalDim2,
            TensorAxis.Dim3 => _fields.GlobalDim3,
            TensorAxis.Dim4 => _fields.GlobalDim4,
            _ => throw new ArgumentOutOfRangeException(nameof(ord), ord, "Dimension ordinal must be in 0..4."),
        };

    internal void SetGlobalDim(uint ord, ulong value)
    {
        switch ((TensorAxis)ord)
        {
            case TensorAxis.Dim0:
                _fields.GlobalDim0 = value;
                break;
            case TensorAxis.Dim1:
                _fields.GlobalDim1 = value;
                break;
            case TensorAxis.Dim2:
                _fields.GlobalDim2 = value;
                break;
            case TensorAxis.Dim3:
                _fields.GlobalDim3 = value;
                break;
            case TensorAxis.Dim4:
                _fields.GlobalDim4 = value;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(ord), ord, "Dimension ordinal must be in 0..4.");
        }
    }

    internal readonly ulong GetGlobalStride(uint ord) =>
        (TensorAxis)ord switch
        {
            TensorAxis.Dim0 => _fields.GlobalStride0,
            TensorAxis.Dim1 => _fields.GlobalStride1,
            TensorAxis.Dim2 => _fields.GlobalStride2,
            TensorAxis.Dim3 => _fields.GlobalStride3,
            _ => throw new ArgumentOutOfRangeException(nameof(ord), ord, "Stride ordinal must be in 0..3."),
        };

    internal void SetGlobalStride(uint ord, ulong value)
    {
        switch ((TensorAxis)ord)
        {
            case TensorAxis.Dim0:
                _fields.GlobalStride0 = value;
                break;
            case TensorAxis.Dim1:
                _fields.GlobalStride1 = value;
                break;
            case TensorAxis.Dim2:
                _fields.GlobalStride2 = value;
                break;
            case TensorAxis.Dim3:
                _fields.GlobalStride3 = value;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(ord), ord, "Stride ordinal must be in 0..3.");
        }
    }

    internal readonly uint GetBoxDim(uint ord) =>
        (TensorAxis)ord switch
        {
            TensorAxis.Dim0 => _fields.BoxDim0,
            TensorAxis.Dim1 => _fields.BoxDim1,
            TensorAxis.Dim2 => _fields.BoxDim2,
            TensorAxis.Dim3 => _fields.BoxDim3,
            TensorAxis.Dim4 => _fields.BoxDim4,
            _ => throw new ArgumentOutOfRangeException(nameof(ord), ord, "Box dimension ordinal must be in 0..4."),
        };

    internal void SetBoxDim(uint ord, uint value)
    {
        switch ((TensorAxis)ord)
        {
            case TensorAxis.Dim0:
                _fields.BoxDim0 = value;
                break;
            case TensorAxis.Dim1:
                _fields.BoxDim1 = value;
                break;
            case TensorAxis.Dim2:
                _fields.BoxDim2 = value;
                break;
            case TensorAxis.Dim3:
                _fields.BoxDim3 = value;
                break;
            case TensorAxis.Dim4:
                _fields.BoxDim4 = value;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(ord), ord, "Box dimension ordinal must be in 0..4.");
        }
    }

    internal readonly uint GetElementStride(uint ord) =>
        (TensorAxis)ord switch
        {
            TensorAxis.Dim0 => _fields.ElementStride0,
            TensorAxis.Dim1 => _fields.ElementStride1,
            TensorAxis.Dim2 => _fields.ElementStride2,
            TensorAxis.Dim3 => _fields.ElementStride3,
            TensorAxis.Dim4 => _fields.ElementStride4,
            _ => throw new ArgumentOutOfRangeException(nameof(ord), ord, "Element stride ordinal must be in 0..4."),
        };

    internal void SetElementStride(uint ord, uint value)
    {
        switch ((TensorAxis)ord)
        {
            case TensorAxis.Dim0:
                _fields.ElementStride0 = value;
                break;
            case TensorAxis.Dim1:
                _fields.ElementStride1 = value;
                break;
            case TensorAxis.Dim2:
                _fields.ElementStride2 = value;
                break;
            case TensorAxis.Dim3:
                _fields.ElementStride3 = value;
                break;
            case TensorAxis.Dim4:
                _fields.ElementStride4 = value;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(ord), ord, "Element stride ordinal must be in 0..4.");
        }
    }

    /// <summary>Compares two tensor maps for bitwise equality across all 128 bytes.</summary>
    public static bool operator ==(CUtensorMap left, CUtensorMap right) => left.Equals(right);

    /// <summary>Compares two tensor maps for bitwise inequality across all 128 bytes.</summary>
    public static bool operator !=(CUtensorMap left, CUtensorMap right) => !left.Equals(right);

    /// <summary>Compares this tensor map with another across all 128 bytes.</summary>
    public readonly bool Equals(CUtensorMap other) =>
        AsBytes(in this).SequenceEqual(AsBytes(in other));

    /// <inheritdoc/>
    public override readonly bool Equals(object? obj) => obj is CUtensorMap other && Equals(other);

    /// <inheritdoc/>
    public override readonly int GetHashCode()
    {
        var hash = default(HashCode);
        hash.AddBytes(AsBytes(in this));
        return hash.ToHashCode();
    }

    private static ReadOnlySpan<byte> AsBytes(ref readonly CUtensorMap value) =>
        MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref Unsafe.AsRef(in value), 1));

    private enum TensorAxis : uint
    {
        Dim0 = 0,
        Dim1 = 1,
        Dim2 = 2,
        Dim3 = 3,
        Dim4 = 4,
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TensorMapFields
    {
        public ulong GlobalAddress;
        public ulong GlobalDim0;
        public ulong GlobalDim1;
        public ulong GlobalDim2;
        public ulong GlobalDim3;
        public ulong GlobalDim4;
        public ulong GlobalStride0;
        public ulong GlobalStride1;
        public ulong GlobalStride2;
        public ulong GlobalStride3;
        public uint BoxDim0;
        public uint BoxDim1;
        public uint BoxDim2;
        public uint BoxDim3;
        public uint BoxDim4;
        public uint ElementStride0;
        public uint ElementStride1;
        public uint ElementStride2;
        public uint ElementStride3;
        public uint ElementStride4;
        public byte Rank;
        public byte DataType;
        public byte Interleave;
        public byte Swizzle;
        public byte SwizzleAtomicity;
        public byte L2Promotion;
        public byte OobFill;
        public byte Flags;
    }
}
