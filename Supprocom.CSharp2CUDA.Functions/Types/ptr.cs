using System.Diagnostics.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Represents a typed CUDA Tile pointer backed by a <see cref="Memory{T}"/> buffer and element offset.</summary>
/// <typeparam name="T">The pointed-to element type.</typeparam>
/// <remarks>
/// <para>
/// C# does not allow user-defined generic operators introducing a second type parameter, so pointer-plus-tile arithmetic
/// is exposed via <see cref="ct.add{T, S}(ptr{T}, in tile{int, S})"/> in addition to scalar pointer arithmetic.
/// </para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
/// </remarks>
[CudaName("*")]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA represents pointer offsets with + and -; tile offsets use ct.add.")]
public readonly struct ptr<T>
    where T : unmanaged
{
    internal ptr(Memory<T> memory, int offset)
    {
        Memory = memory;
        Offset = offset;
    }

    internal Memory<T> Memory { get; }

    internal int Offset { get; }

    internal bool InBounds => Offset >= 0 && Offset < Memory.Length;

    internal int ValidateOffset(string paramName)
    {
        if (!InBounds)
        {
            throw new ArgumentOutOfRangeException(paramName, Offset, $"Pointer offset {Offset} is outside memory length {Memory.Length}.");
        }

        return Offset;
    }

    internal ref T ElementRef(string paramName = "address") =>
        ref Memory.Span[ValidateOffset(paramName)];

    /// <summary>Returns a pointer offset forward by <paramref name="offset"/> elements.</summary>
    public static ptr<T> operator +(ptr<T> address, int offset) =>
        new(address.Memory, unchecked(address.Offset + offset));

    /// <summary>Returns a pointer offset backward by <paramref name="offset"/> elements.</summary>
    public static ptr<T> operator -(ptr<T> address, int offset) =>
        new(address.Memory, unchecked(address.Offset - offset));
}
