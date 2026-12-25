using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Emulation;

/// <summary>CUDA's dim3: the size of a grid or a block, 12 bytes aligned to 4.</summary>
/// <remarks>
/// <para>
/// A component that isn't given is 1: <c>new dim3(5)</c> is (5, 1, 1) and <c>new dim3()</c> is (1, 1, 1).
/// C#'s <c>default(dim3)</c>, which is also what a new array holds, has all components 0.
/// </para>
/// <para>Result: exact.</para>
/// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
/// </remarks>
[CudaName("dim3")]
[StructLayout(LayoutKind.Sequential)]
public record struct dim3
{
    /// <summary>The x component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public uint x;

    /// <summary>The y component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public uint y;

    /// <summary>The z component.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public uint z;

    /// <summary>Makes (1, 1, 1).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public dim3()
        : this(1)
    {
    }

    /// <summary>Makes (x, 1, 1).</summary>
    /// <param name="x">The x component.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public dim3(uint x)
        : this(x, 1, 1)
    {
    }

    /// <summary>Makes (x, y, 1).</summary>
    /// <param name="x">The x component.</param>
    /// <param name="y">The y component.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public dim3(uint x, uint y)
        : this(x, y, 1)
    {
    }

    /// <summary>Makes a size from its components.</summary>
    /// <param name="x">The x component.</param>
    /// <param name="y">The y component.</param>
    /// <param name="z">The z component.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public dim3(uint x, uint y, uint z)
    {
        this.x = x;
        this.y = y;
        this.z = z;
    }

    /// <summary>Makes a size from the components of a <see cref="uint3"/>.</summary>
    /// <param name="v">The components.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    public dim3(uint3 v)
        : this(v.x, v.y, v.z)
    {
    }

    /// <summary>A size of (x, 1, 1).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("dim3")]
    public static implicit operator dim3(uint x) => new(x);

    /// <summary>The size with the components of <paramref name="v"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("dim3")]
    public static implicit operator dim3(uint3 v) => new(v);

    /// <summary>The components of <paramref name="v"/> as a <see cref="uint3"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("operator uint3")]
    public static implicit operator uint3(dim3 v) => v.Touint3();

    /// <summary>Makes (x, 1, 1), as the conversion from <see cref="uint"/> does.</summary>
    /// <param name="x">The x component.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("dim3")]
    public static dim3 FromUInt32(uint x) => new(x);

    /// <summary>Makes a size from a <see cref="uint3"/>, as the conversion does.</summary>
    /// <param name="v">The components.</param>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("dim3")]
    public static dim3 Fromuint3(uint3 v) => new(v);

    /// <summary>The components as a <see cref="uint3"/>, as the conversion gives them.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "Built-in Variables".</para>
    /// </remarks>
    [CudaName("operator uint3")]
    public readonly uint3 Touint3() => new() { x = x, y = y, z = z };
}
