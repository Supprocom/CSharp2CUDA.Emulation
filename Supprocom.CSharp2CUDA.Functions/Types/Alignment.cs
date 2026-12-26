using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Overlaps a vector type's components to give it the alignment of <typeparamref name="T"/>: C# gives a struct
/// only the alignment of its fields. It holds no value of its own, so all instances are equal and it leaves
/// the equality of the type around it to the components.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal readonly struct Alignment<T> : IEquatable<Alignment<T>>
    where T : struct
{
    private readonly T _unused;

    public bool Equals(Alignment<T> other) => true;

    public override bool Equals(object? obj) => obj is Alignment<T>;

    public override int GetHashCode() => 0;
}
