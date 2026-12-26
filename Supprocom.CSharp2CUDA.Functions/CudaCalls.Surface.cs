using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D surface object at byte offset <paramref name="x"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para><paramref name="x"/> must be a multiple of <c>sizeof(T)</c>, otherwise <see cref="ArgumentException"/> is thrown.</para>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero; unaligned <paramref name="x"/> and clamp when row width &lt; <c>sizeof(T)</c> follow the package rules.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1Dread")]
    public static T surf1Dread<T>(cudaSurfaceObject_t surfObj, int x)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, 0, 0, SurfaceShape.OneD, null, null, cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D surface object at byte offset <paramref name="x"/>.</summary>
    /// <remarks>
    /// <para><paramref name="x"/> must be a multiple of <c>sizeof(T)</c> in every boundary mode, otherwise <see cref="ArgumentException"/> is thrown.</para>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero; unaligned <paramref name="x"/> and clamp when row width &lt; <c>sizeof(T)</c> follow the package rules.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1Dread")]
    public static T surf1Dread<T>(cudaSurfaceObject_t surfObj, int x, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, 0, 0, SurfaceShape.OneD, null, null, boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D surface object into <paramref name="data"/> at byte offset <paramref name="x"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1Dread")]
    public static void surf1Dread<T>(out T data, cudaSurfaceObject_t surfObj, int x)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, 0, 0, SurfaceShape.OneD, null, null, cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D surface object into <paramref name="data"/> at byte offset <paramref name="x"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1Dread")]
    public static void surf1Dread<T>(out T data, cudaSurfaceObject_t surfObj, int x, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, 0, 0, SurfaceShape.OneD, null, null, boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a 1D surface object at byte offset <paramref name="x"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surf1Dwrite")]
    public static void surf1Dwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, 0, 0, SurfaceShape.OneD, null, null, boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D surface object at byte offset <paramref name="x"/> and row <paramref name="y"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2Dread")]
    public static T surf2Dread<T>(cudaSurfaceObject_t surfObj, int x, int y)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, 0, SurfaceShape.TwoD, "y", null, cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D surface object at byte offset <paramref name="x"/> and row <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2Dread")]
    public static T surf2Dread<T>(cudaSurfaceObject_t surfObj, int x, int y, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, 0, SurfaceShape.TwoD, "y", null, boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D surface object into <paramref name="data"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2Dread")]
    public static void surf2Dread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, 0, SurfaceShape.TwoD, "y", null, cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D surface object into <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2Dread")]
    public static void surf2Dread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, 0, SurfaceShape.TwoD, "y", null, boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a 2D surface object at byte offset <paramref name="x"/> and row <paramref name="y"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surf2Dwrite")]
    public static void surf2Dwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, y, 0, SurfaceShape.TwoD, "y", null, boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 3D surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and slice <paramref name="z"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf3Dread")]
    public static T surf3Dread<T>(cudaSurfaceObject_t surfObj, int x, int y, int z)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, z, SurfaceShape.ThreeD, "y", "z", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 3D surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and slice <paramref name="z"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf3Dread")]
    public static T surf3Dread<T>(cudaSurfaceObject_t surfObj, int x, int y, int z, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, z, SurfaceShape.ThreeD, "y", "z", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 3D surface object into <paramref name="data"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf3Dread")]
    public static void surf3Dread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int z)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, z, SurfaceShape.ThreeD, "y", "z", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 3D surface object into <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf3Dread")]
    public static void surf3Dread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int z, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, z, SurfaceShape.ThreeD, "y", "z", boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a 3D surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and slice <paramref name="z"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surf3Dwrite")]
    public static void surf3Dwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int z,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, y, z, SurfaceShape.ThreeD, "y", "z", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D layered surface object at byte offset <paramref name="x"/> and <paramref name="layer"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1DLayeredread")]
    public static T surf1DLayeredread<T>(cudaSurfaceObject_t surfObj, int x, int layer)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, 0, layer, SurfaceShape.OneDLayered, null, "layer", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D layered surface object at byte offset <paramref name="x"/> and <paramref name="layer"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1DLayeredread")]
    public static T surf1DLayeredread<T>(cudaSurfaceObject_t surfObj, int x, int layer, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, 0, layer, SurfaceShape.OneDLayered, null, "layer", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D layered surface object into <paramref name="data"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1DLayeredread")]
    public static void surf1DLayeredread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int layer)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, 0, layer, SurfaceShape.OneDLayered, null, "layer", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 1D layered surface object into <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf1DLayeredread")]
    public static void surf1DLayeredread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int layer, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, 0, layer, SurfaceShape.OneDLayered, null, "layer", boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a 1D layered surface object at byte offset <paramref name="x"/> and <paramref name="layer"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surf1DLayeredwrite")]
    public static void surf1DLayeredwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int layer,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, 0, layer, SurfaceShape.OneDLayered, null, "layer", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D layered surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="layer"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2DLayeredread")]
    public static T surf2DLayeredread<T>(cudaSurfaceObject_t surfObj, int x, int y, int layer)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, layer, SurfaceShape.TwoDLayered, "y", "layer", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D layered surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="layer"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2DLayeredread")]
    public static T surf2DLayeredread<T>(cudaSurfaceObject_t surfObj, int x, int y, int layer, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, layer, SurfaceShape.TwoDLayered, "y", "layer", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D layered surface object into <paramref name="data"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2DLayeredread")]
    public static void surf2DLayeredread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int layer)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, layer, SurfaceShape.TwoDLayered, "y", "layer", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a 2D layered surface object into <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surf2DLayeredread")]
    public static void surf2DLayeredread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int layer, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, layer, SurfaceShape.TwoDLayered, "y", "layer", boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a 2D layered surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="layer"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surf2DLayeredwrite")]
    public static void surf2DLayeredwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int layer,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, y, layer, SurfaceShape.TwoDLayered, "y", "layer", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a cubemap surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="face"/> (0..5) using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapread")]
    public static T surfCubemapread<T>(cudaSurfaceObject_t surfObj, int x, int y, int face)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, face, SurfaceShape.Cubemap, "y", "face", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a cubemap surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="face"/> (0..5).</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapread")]
    public static T surfCubemapread<T>(cudaSurfaceObject_t surfObj, int x, int y, int face, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, face, SurfaceShape.Cubemap, "y", "face", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a cubemap surface object into <paramref name="data"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapread")]
    public static void surfCubemapread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int face)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, face, SurfaceShape.Cubemap, "y", "face", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a cubemap surface object into <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapread")]
    public static void surfCubemapread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int face, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, face, SurfaceShape.Cubemap, "y", "face", boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a cubemap surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="face"/> (0..5).</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapwrite")]
    public static void surfCubemapwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int face,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, y, face, SurfaceShape.Cubemap, "y", "face", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a layered cubemap surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="layerFace"/> (6*cube + face) using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapLayeredread")]
    public static T surfCubemapLayeredread<T>(cudaSurfaceObject_t surfObj, int x, int y, int layerFace)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, layerFace, SurfaceShape.CubemapLayered, "y", "layerFace", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a layered cubemap surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="layerFace"/> (6*cube + face).</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; unmapped sparse memory reads zero.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapLayeredread")]
    public static T surfCubemapLayeredread<T>(cudaSurfaceObject_t surfObj, int x, int y, int layerFace, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        SurfaceRead<T>(surfObj, x, y, layerFace, SurfaceShape.CubemapLayered, "y", "layerFace", boundaryMode);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a layered cubemap surface object into <paramref name="data"/> using <see cref="cudaSurfaceBoundaryMode.cudaBoundaryModeTrap"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapLayeredread")]
    public static void surfCubemapLayeredread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int layerFace)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, layerFace, SurfaceShape.CubemapLayered, "y", "layerFace", cudaSurfaceBoundaryMode.cudaBoundaryModeTrap);

    /// <summary>Reads a value of type <typeparamref name="T"/> from a layered cubemap surface object into <paramref name="data"/>.</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; identical to the value-returning overload.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>suld</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapLayeredread")]
    public static void surfCubemapLayeredread<T>(out T data, cudaSurfaceObject_t surfObj, int x, int y, int layerFace, cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged =>
        data = SurfaceRead<T>(surfObj, x, y, layerFace, SurfaceShape.CubemapLayered, "y", "layerFace", boundaryMode);

    /// <summary>Writes <paramref name="data"/> to a layered cubemap surface object at byte offset <paramref name="x"/>, row <paramref name="y"/>, and <paramref name="layerFace"/> (6*cube + face).</summary>
    /// <remarks>
    /// <para>Result: exact unformatted copy of <c>sizeof(T)</c> bytes; writes to unmapped sparse memory or out-of-range <c>Zero</c> accesses are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management"; CUDA C++ Programming Guide, "Surface Functions"; PTX ISA 9.5, <c>sust</c>.</para>
    /// </remarks>
    [CudaName("surfCubemapLayeredwrite")]
    public static void surfCubemapLayeredwrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int layerFace,
        cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        where T : unmanaged =>
        SurfaceWrite(data, surfObj, x, y, layerFace, SurfaceShape.CubemapLayered, "y", "layerFace", boundaryMode);

    private static unsafe T SurfaceRead<T>(
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int z,
        SurfaceShape shape,
        string? yParam,
        string? zParam,
        cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged
    {
        if (!TryResolveSurfaceAddress<T>(surfObj, x, y, z, shape, yParam, zParam, boundaryMode, out var address))
        {
            return default;
        }

        T result = default;
        NativeMemory.Copy(address, &result, (nuint)sizeof(T));
        return result;
    }

    private static unsafe void SurfaceWrite<T>(
        T data,
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int z,
        SurfaceShape shape,
        string? yParam,
        string? zParam,
        cudaSurfaceBoundaryMode boundaryMode)
        where T : unmanaged
    {
        if (TryResolveSurfaceAddress<T>(surfObj, x, y, z, shape, yParam, zParam, boundaryMode, out var address))
        {
            Unsafe.WriteUnaligned(address, data);
        }
    }

    private static unsafe bool TryResolveSurfaceAddress<T>(
        cudaSurfaceObject_t surfObj,
        int x,
        int y,
        int z,
        SurfaceShape shape,
        string? yParam,
        string? zParam,
        cudaSurfaceBoundaryMode boundaryMode,
        out byte* address)
        where T : unmanaged
    {
        address = null;
        var entry = TextureRegistry.GetSurfaceObject(surfObj.Handle).ArrayEntry;
        if (!TextureValidation.IsChannelElementType<T>())
        {
            throw new ArgumentException($"Type '{typeof(T).Name}' is not a valid CUDA surface element type.", nameof(surfObj));
        }

        if (!MatchesSurfaceShape(entry, shape))
        {
            throw new ArgumentException("Surface object array shape does not match this surface function.", nameof(surfObj));
        }

        var size = Unsafe.SizeOf<T>();
        if ((x & (size - 1)) != 0)
        {
            throw new ArgumentException("Surface byte offset x must be a multiple of sizeof(T).", nameof(x));
        }

        if ((uint)boundaryMode > (uint)cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
        {
            throw new ArgumentException("Invalid surface boundary mode.", nameof(boundaryMode));
        }

        var widthBytes = (long)entry.RowPitchBytes;
        var xBad = x < 0 || (long)x + size > widthBytes;
        var yBad = yParam is not null && (y < 0 || (long)y >= (long)entry.Height);
        var zBad = zParam is not null && (z < 0 || (long)z >= (long)entry.Slices);
        if (xBad || yBad || zBad)
        {
            if (boundaryMode == cudaSurfaceBoundaryMode.cudaBoundaryModeTrap)
            {
                var badParam = xBad
                    ? nameof(x)
                    : yBad
                        ? yParam ?? throw new UnreachableException("yBad can only be true when yParam is non-null.")
                        : zParam ?? throw new UnreachableException("zBad can only be true when zParam is non-null.");
                throw new ArgumentOutOfRangeException(badParam, "Surface coordinate is out of bounds.");
            }

            if (boundaryMode == cudaSurfaceBoundaryMode.cudaBoundaryModeZero || widthBytes < size)
            {
                return false;
            }
        }

        var maxX = ((widthBytes / size) - 1) * size;
        var ux = x < 0 ? 0 : (nuint)Math.Min((long)x, maxX);
        // UGG override: UGG7001
        // Why: valid zero-based array row indices span 0 to Height - 1.
        var uy = yParam is null || y < 0 ? 0 : (nuint)Math.Min((long)y, (long)entry.Height - 1);
        // UGG override: UGG7001
        // Why: valid zero-based array slice, layer, or face indices span 0 to Slices - 1.
        var uz = zParam is null || z < 0 ? 0 : (nuint)Math.Min((long)z, (long)entry.Slices - 1);
        if (!entry.IsByteRangeMapped(ux, (nuint)size, uy, uz))
        {
            return false;
        }

        address = entry.Data + (uz * entry.SlicePitchBytes) + (uy * entry.RowPitchBytes) + ux;
        return true;
    }

    private static bool MatchesSurfaceShape(TextureArrayEntry entry, SurfaceShape shape) => shape switch
    {
        SurfaceShape.OneD => entry.Is1DOnly,
        SurfaceShape.TwoD => entry.Is2D,
        SurfaceShape.ThreeD => entry.Is3D,
        SurfaceShape.OneDLayered => entry.Is1DLayered,
        SurfaceShape.TwoDLayered => entry.Is2DLayered,
        SurfaceShape.Cubemap => entry.IsCubemapOnly,
        SurfaceShape.CubemapLayered => entry.IsCubemapLayered,
        _ => false,
    };

    private enum SurfaceShape
    {
        OneD,
        TwoD,
        ThreeD,
        OneDLayered,
        TwoDLayered,
        Cubemap,
        CubemapLayered,
    }
}
