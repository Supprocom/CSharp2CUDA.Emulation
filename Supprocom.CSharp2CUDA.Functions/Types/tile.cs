using System.Diagnostics.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>An immutable CUDA Tile value of element type <typeparamref name="T"/> and compile-time shape <typeparamref name="TShape"/>.</summary>
/// <typeparam name="T">The tile element type.</typeparam>
/// <typeparam name="TShape">The compile-time shape marker implementing <see cref="IShape"/>.</typeparam>
/// <remarks>
/// <para>No operation mutates a tile's backing storage in place; every operation returns a new tile value.</para>
/// <para>Result: exact element-wise semantics (integer arithmetic wraps; division by zero throws <see cref="DivideByZeroException"/>; signed overflow wraps).</para>
/// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::tile</c>.</para>
/// </remarks>
[CudaName("cuda::tiles::tile")]
[SuppressMessage(
    "Usage",
    "CA2225:Operator overloads have named alternates",
    Justification = "CUDA Tile exposes the named free functions in ct (add, sub, mul, div); duplicating them on tile would invent non-CUDA public members.")]
public readonly struct tile<T, TShape> : IEquatable<tile<T, TShape>>
    where T : struct
    where TShape : struct, IShape
{
    private readonly T[]? _data;

    internal tile(T[] data) => _data = data;

    internal int Length => _data?.Length ?? TileShape.Count<TShape>();

    internal T this[int index] => _data is null ? TileArithmetic.ZeroUnchecked<T>() : _data[index];

    internal T[] CopyData()
    {
        var count = Length;
        var copy = new T[count];
        if (_data is not null)
        {
            Array.Copy(_data, copy, count);
        }

        return copy;
    }

    /// <summary>Adds two tiles of the same shape element-wise (integer arithmetic wraps).</summary>
    public static tile<T, TShape> operator +(tile<T, TShape> left, tile<T, TShape> right) =>
        MapBinary(left, right, static (a, b) => TileArithmetic.Add(a, b));

    /// <summary>Adds a scalar to every element of a tile.</summary>
    public static tile<T, TShape> operator +(tile<T, TShape> left, T right) =>
        MapScalarRight(left, right, static (a, b) => TileArithmetic.Add(a, b));

    /// <summary>Adds every element of a tile to a scalar.</summary>
    public static tile<T, TShape> operator +(T left, tile<T, TShape> right) =>
        MapScalarLeft(left, right, static (a, b) => TileArithmetic.Add(a, b));

    /// <summary>Subtracts two tiles of the same shape element-wise (integer arithmetic wraps).</summary>
    public static tile<T, TShape> operator -(tile<T, TShape> left, tile<T, TShape> right) =>
        MapBinary(left, right, static (a, b) => TileArithmetic.Sub(a, b));

    /// <summary>Subtracts a scalar from every element of a tile.</summary>
    public static tile<T, TShape> operator -(tile<T, TShape> left, T right) =>
        MapScalarRight(left, right, static (a, b) => TileArithmetic.Sub(a, b));

    /// <summary>Subtracts every element of a tile from a scalar.</summary>
    public static tile<T, TShape> operator -(T left, tile<T, TShape> right) =>
        MapScalarLeft(left, right, static (a, b) => TileArithmetic.Sub(a, b));

    /// <summary>Negates every element (integers wrap, so an unsigned <c>a</c> gives <c>2^n - a</c>).</summary>
    public static tile<T, TShape> operator -(tile<T, TShape> value)
    {
        var count = TileShape.Count<TShape>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileArithmetic.Negate(value[i]);
        }

        return new tile<T, TShape>(result);
    }

    /// <summary>Multiplies two tiles of the same shape element-wise (integer arithmetic wraps).</summary>
    public static tile<T, TShape> operator *(tile<T, TShape> left, tile<T, TShape> right) =>
        MapBinary(left, right, static (a, b) => TileArithmetic.Mul(a, b));

    /// <summary>Multiplies every element of a tile by a scalar.</summary>
    public static tile<T, TShape> operator *(tile<T, TShape> left, T right) =>
        MapScalarRight(left, right, static (a, b) => TileArithmetic.Mul(a, b));

    /// <summary>Multiplies a scalar by every element of a tile.</summary>
    public static tile<T, TShape> operator *(T left, tile<T, TShape> right) =>
        MapScalarLeft(left, right, static (a, b) => TileArithmetic.Mul(a, b));

    /// <summary>Divides two tiles of the same shape element-wise (integer division truncates toward zero; zero throws <see cref="DivideByZeroException"/>).</summary>
    public static tile<T, TShape> operator /(tile<T, TShape> left, tile<T, TShape> right) =>
        MapBinary(left, right, static (a, b) => TileArithmetic.Div(a, b));

    /// <summary>Divides every element of a tile by a scalar.</summary>
    public static tile<T, TShape> operator /(tile<T, TShape> left, T right) =>
        MapScalarRight(left, right, static (a, b) => TileArithmetic.Div(a, b));

    /// <summary>Divides a scalar by every element of a tile.</summary>
    public static tile<T, TShape> operator /(T left, tile<T, TShape> right) =>
        MapScalarLeft(left, right, static (a, b) => TileArithmetic.Div(a, b));

    /// <summary>Compares two tiles element-wise for less-than.</summary>
    public static tile<bool, TShape> operator <(tile<T, TShape> left, tile<T, TShape> right) =>
        CompareBinary(left, right, static (a, b) => TileArithmetic.LessThan(a, b));

    /// <summary>Compares each tile element against a scalar for less-than.</summary>
    public static tile<bool, TShape> operator <(tile<T, TShape> left, T right) =>
        CompareScalarRight(left, right, static (a, b) => TileArithmetic.LessThan(a, b));

    /// <summary>Compares a scalar against each tile element for less-than.</summary>
    public static tile<bool, TShape> operator <(T left, tile<T, TShape> right) =>
        CompareScalarLeft(left, right, static (a, b) => TileArithmetic.LessThan(a, b));

    /// <summary>Compares two tiles element-wise for less-than-or-equal.</summary>
    public static tile<bool, TShape> operator <=(tile<T, TShape> left, tile<T, TShape> right) =>
        CompareBinary(left, right, static (a, b) => TileArithmetic.LessOrEqual(a, b));

    /// <summary>Compares each tile element against a scalar for less-than-or-equal.</summary>
    public static tile<bool, TShape> operator <=(tile<T, TShape> left, T right) =>
        CompareScalarRight(left, right, static (a, b) => TileArithmetic.LessOrEqual(a, b));

    /// <summary>Compares a scalar against each tile element for less-than-or-equal.</summary>
    public static tile<bool, TShape> operator <=(T left, tile<T, TShape> right) =>
        CompareScalarLeft(left, right, static (a, b) => TileArithmetic.LessOrEqual(a, b));

    /// <summary>Compares two tiles element-wise for greater-than.</summary>
    public static tile<bool, TShape> operator >(tile<T, TShape> left, tile<T, TShape> right) =>
        CompareBinary(left, right, static (a, b) => TileArithmetic.GreaterThan(a, b));

    /// <summary>Compares each tile element against a scalar for greater-than.</summary>
    public static tile<bool, TShape> operator >(tile<T, TShape> left, T right) =>
        CompareScalarRight(left, right, static (a, b) => TileArithmetic.GreaterThan(a, b));

    /// <summary>Compares a scalar against each tile element for greater-than.</summary>
    public static tile<bool, TShape> operator >(T left, tile<T, TShape> right) =>
        CompareScalarLeft(left, right, static (a, b) => TileArithmetic.GreaterThan(a, b));

    /// <summary>Compares two tiles element-wise for greater-than-or-equal.</summary>
    public static tile<bool, TShape> operator >=(tile<T, TShape> left, tile<T, TShape> right) =>
        CompareBinary(left, right, static (a, b) => TileArithmetic.GreaterOrEqual(a, b));

    /// <summary>Compares each tile element against a scalar for greater-than-or-equal.</summary>
    public static tile<bool, TShape> operator >=(tile<T, TShape> left, T right) =>
        CompareScalarRight(left, right, static (a, b) => TileArithmetic.GreaterOrEqual(a, b));

    /// <summary>Compares a scalar against each tile element for greater-than-or-equal.</summary>
    public static tile<bool, TShape> operator >=(T left, tile<T, TShape> right) =>
        CompareScalarLeft(left, right, static (a, b) => TileArithmetic.GreaterOrEqual(a, b));

    /// <summary>Compares two tiles element-wise for equality.</summary>
    public static tile<bool, TShape> operator ==(tile<T, TShape> left, tile<T, TShape> right) =>
        CompareBinary(left, right, static (a, b) => TileArithmetic.Equal(a, b));

    /// <summary>Compares each tile element against a scalar for equality.</summary>
    public static tile<bool, TShape> operator ==(tile<T, TShape> left, T right) =>
        CompareScalarRight(left, right, static (a, b) => TileArithmetic.Equal(a, b));

    /// <summary>Compares a scalar against each tile element for equality.</summary>
    public static tile<bool, TShape> operator ==(T left, tile<T, TShape> right) =>
        CompareScalarLeft(left, right, static (a, b) => TileArithmetic.Equal(a, b));

    /// <summary>Compares two tiles element-wise for inequality.</summary>
    public static tile<bool, TShape> operator !=(tile<T, TShape> left, tile<T, TShape> right) =>
        CompareBinary(left, right, static (a, b) => !TileArithmetic.Equal(a, b));

    /// <summary>Compares each tile element against a scalar for inequality.</summary>
    public static tile<bool, TShape> operator !=(tile<T, TShape> left, T right) =>
        CompareScalarRight(left, right, static (a, b) => !TileArithmetic.Equal(a, b));

    /// <summary>Compares a scalar against each tile element for inequality.</summary>
    public static tile<bool, TShape> operator !=(T left, tile<T, TShape> right) =>
        CompareScalarLeft(left, right, static (a, b) => !TileArithmetic.Equal(a, b));

    /// <summary>Determines whether all elements match <paramref name="other"/> using default element equality.</summary>
    public bool Equals(tile<T, TShape> other)
    {
        var count = Length;
        var comparer = EqualityComparer<T>.Default;
        for (var i = 0; i < count; i++)
        {
            if (!comparer.Equals(this[i], other[i]))
            {
                return false;
            }
        }

        return true;
    }

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is tile<T, TShape> other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode()
    {
        var hash = new HashCode();
        var count = Length;
        for (var i = 0; i < count; i++)
        {
            hash.Add(this[i]);
        }

        return hash.ToHashCode();
    }

    private static tile<T, TShape> MapBinary(tile<T, TShape> left, tile<T, TShape> right, Func<T, T, T> op)
    {
        var count = TileShape.Count<TShape>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(left[i], right[i]);
        }

        return new tile<T, TShape>(result);
    }

    private static tile<T, TShape> MapScalarRight(tile<T, TShape> left, T right, Func<T, T, T> op)
    {
        var count = TileShape.Count<TShape>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(left[i], right);
        }

        return new tile<T, TShape>(result);
    }

    private static tile<T, TShape> MapScalarLeft(T left, tile<T, TShape> right, Func<T, T, T> op)
    {
        var count = TileShape.Count<TShape>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(left, right[i]);
        }

        return new tile<T, TShape>(result);
    }

    private static tile<bool, TShape> CompareBinary(tile<T, TShape> left, tile<T, TShape> right, Func<T, T, bool> op)
    {
        var count = TileShape.Count<TShape>();
        var result = new bool[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(left[i], right[i]);
        }

        return new tile<bool, TShape>(result);
    }

    private static tile<bool, TShape> CompareScalarRight(tile<T, TShape> left, T right, Func<T, T, bool> op)
    {
        var count = TileShape.Count<TShape>();
        var result = new bool[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(left[i], right);
        }

        return new tile<bool, TShape>(result);
    }

    private static tile<bool, TShape> CompareScalarLeft(T left, tile<T, TShape> right, Func<T, T, bool> op)
    {
        var count = TileShape.Count<TShape>();
        var result = new bool[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(left, right[i]);
        }

        return new tile<bool, TShape>(result);
    }
}
