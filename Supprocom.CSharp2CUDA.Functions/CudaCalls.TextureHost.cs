using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    // UGG override: UGG7001
    // Why: package row pitch alignment for cudaMallocPitch is 64 bytes (note AMD HIP uses 256 bytes; CUDA leaves pitch device-dependent).
    private const nuint PitchAlignment = 64;

    /// <summary>Default array allocation flag.</summary>
    /// <remarks>
    /// <para>Result: exact value 0.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaArrayDefault")]
    public const uint cudaArrayDefault = 0;

    /// <summary>Allocates a layered array whose extent depth specifies the layer count.</summary>
    /// <remarks>
    /// <para>Result: exact value 1.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaArrayLayered")]
    public const uint cudaArrayLayered = 1;

    /// <summary>Allows a CUDA array to be bound to a surface object for surface reads and writes.</summary>
    /// <remarks>
    /// <para>Result: exact value 2.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaArraySurfaceLoadStore")]
    public const uint cudaArraySurfaceLoadStore = 2;

    /// <summary>Allocates a cubemap array with square faces and depth 6 (or a multiple of 6 when layered).</summary>
    /// <remarks>
    /// <para>Result: exact value 4.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaArrayCubemap")]
    public const uint cudaArrayCubemap = 4;

    /// <summary>Allows texture gather operations on a 2D CUDA array.</summary>
    /// <remarks>
    /// <para>Result: exact value 8.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaArrayTextureGather")]
    public const uint cudaArrayTextureGather = 8;

    /// <summary>Allocates a sparse CUDA array or mipmapped array whose tiles start unmapped.</summary>
    /// <remarks>
    /// <para>Result: exact value 0x40.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaArraySparse")]
    public const uint cudaArraySparse = 0x40;

    // UGG override: UGG7001
    // Why: CUDA Runtime API defines cudaArraySparsePropertiesSingleMipTail as flag value 1.
    private const uint SparsePropertiesSingleMipTailValue = 1;

    /// <summary>Indicates that a sparse mipmapped array stores a single combined mip tail.</summary>
    /// <remarks>
    /// <para>Result: exact value 1.</para>
    /// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaArraySparseProperties</c>.</para>
    /// </remarks>
    [CudaName("cudaArraySparsePropertiesSingleMipTail")]
    public const uint cudaArraySparsePropertiesSingleMipTail = SparsePropertiesSingleMipTailValue;

    /// <summary>Constructs a channel format descriptor from explicit component bit widths and kind.</summary>
    /// <remarks>
    /// <para>Result: exact; validation occurs during array allocation or texture object creation.</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDesc")]
    public static cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, cudaChannelFormatKind f) =>
        new() { x = x, y = y, z = z, w = w, f = f };

    /// <summary>Constructs a channel format descriptor matching element type <typeparamref name="T"/>.</summary>
    /// <remarks>
    /// <para>Supports <c>sbyte</c>, <c>byte</c>, <c>short</c>, <c>ushort</c>, <c>int</c>, <c>uint</c>, <c>float</c>, <see cref="Half"/>, their 1-, 2-, and 4-component CUDA vectors, and <see cref="Half2"/>; other types throw <see cref="NotSupportedException"/>.</para>
    /// <para>Result: exact bit widths and format kind.</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDesc")]
    public static cudaChannelFormatDesc cudaCreateChannelDesc<T>()
    {
        if (typeof(T) == typeof(sbyte) || typeof(T) == typeof(char1))
        {
            return cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(char2))
        {
            return cudaCreateChannelDesc(8, 8, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(char4))
        {
            return cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(byte) || typeof(T) == typeof(uchar1))
        {
            return cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        if (typeof(T) == typeof(uchar2))
        {
            return cudaCreateChannelDesc(8, 8, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        if (typeof(T) == typeof(uchar4))
        {
            return cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        return CreateWideChannelDesc<T>();
    }

    /// <summary>Constructs a channel format descriptor for a single 16-bit floating-point channel.</summary>
    /// <remarks>
    /// <para>Result: exact (16, 0, 0, 0, <see cref="cudaChannelFormatKind.cudaChannelFormatKindFloat"/>).</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDescHalf</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDescHalf")]
    public static cudaChannelFormatDesc cudaCreateChannelDescHalf() =>
        cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);

    /// <summary>Constructs a channel format descriptor for a 1-component 16-bit floating-point vector.</summary>
    /// <remarks>
    /// <para>Result: exact (16, 0, 0, 0, <see cref="cudaChannelFormatKind.cudaChannelFormatKindFloat"/>).</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDescHalf1</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDescHalf1")]
    public static cudaChannelFormatDesc cudaCreateChannelDescHalf1() =>
        cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);

    /// <summary>Constructs a channel format descriptor for a 2-component 16-bit floating-point vector.</summary>
    /// <remarks>
    /// <para>Result: exact (16, 16, 0, 0, <see cref="cudaChannelFormatKind.cudaChannelFormatKindFloat"/>).</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDescHalf2</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDescHalf2")]
    public static cudaChannelFormatDesc cudaCreateChannelDescHalf2() =>
        cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);

    /// <summary>Constructs a channel format descriptor for a 4-component 16-bit floating-point vector.</summary>
    /// <remarks>
    /// <para>Result: exact (16, 16, 16, 16, <see cref="cudaChannelFormatKind.cudaChannelFormatKindFloat"/>).</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDescHalf4</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDescHalf4")]
    public static cudaChannelFormatDesc cudaCreateChannelDescHalf4() =>
        cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKind.cudaChannelFormatKindFloat);

    /// <summary>Constructs a channel format descriptor for the NV12 8-bit 4:2:0 semi-planar format.</summary>
    /// <remarks>
    /// <para>Result: exact (8, 8, 8, 0, <see cref="cudaChannelFormatKind.cudaChannelFormatKindNV12"/>).</para>
    /// <para>Source: CUDA Runtime API, "Texture Reference Management", <c>cudaCreateChannelDescNV12</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateChannelDescNV12")]
    public static cudaChannelFormatDesc cudaCreateChannelDescNV12() =>
        cudaCreateChannelDesc(8, 8, 8, 0, cudaChannelFormatKind.cudaChannelFormatKindNV12);

    /// <summary>Allocates a zero-filled 1D CUDA array backed by native memory with unpadded rows.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors or dimensions.</para>
    /// <para>Result: exact densely packed layout with x varying fastest; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocArray")]
    public static void cudaMallocArray(
        out cudaArray_t array,
        ref readonly cudaChannelFormatDesc desc,
        nuint width)
    {
        var extent = make_cudaExtent(width, 0, 0);
        array = AllocateCudaArray(desc, extent, cudaArrayDefault, nameof(width));
    }

    /// <summary>Allocates a zero-filled 1D or 2D CUDA array backed by native memory with unpadded rows.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors or dimensions.</para>
    /// <para>Result: exact densely packed row-major layout with x varying fastest; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocArray")]
    public static void cudaMallocArray(
        out cudaArray_t array,
        ref readonly cudaChannelFormatDesc desc,
        nuint width,
        nuint height)
    {
        var extent = make_cudaExtent(width, height, 0);
        array = AllocateCudaArray(desc, extent, cudaArrayDefault, nameof(width));
    }

    /// <summary>Allocates a zero-filled 1D or 2D CUDA array backed by native memory with unpadded rows.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors, flags, or dimensions.</para>
    /// <para>Result: exact densely packed row-major layout with x varying fastest; sparse arrays start with all tiles unmapped; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocArray")]
    public static void cudaMallocArray(
        out cudaArray_t array,
        ref readonly cudaChannelFormatDesc desc,
        nuint width,
        nuint height,
        uint flags)
    {
        var extent = make_cudaExtent(width, height, 0);
        array = AllocateCudaArray(desc, extent, flags, nameof(width));
    }

    /// <summary>Allocates a zero-filled 1D, 2D, or 3D CUDA array backed by native memory using <see cref="cudaArrayDefault"/>.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors or array shapes.</para>
    /// <para>Result: exact densely packed layout with x fastest, then y, then z; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMalloc3DArray")]
    public static void cudaMalloc3DArray(
        out cudaArray_t array,
        ref readonly cudaChannelFormatDesc desc,
        cudaExtent extent) =>
        array = AllocateCudaArray(desc, extent, cudaArrayDefault, nameof(extent));

    /// <summary>Allocates a zero-filled 1D, 2D, 3D, layered, or cubemap CUDA array backed by native memory.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors, flags, or array shapes.</para>
    /// <para>Result: exact densely packed layout with x fastest, then y, then z or layer; sparse arrays start with all tiles unmapped; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMalloc3DArray")]
    public static void cudaMalloc3DArray(
        out cudaArray_t array,
        ref readonly cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags) =>
        array = AllocateCudaArray(desc, extent, flags, nameof(extent));

    /// <summary>Allocates a zero-filled CUDA mipmapped array using <see cref="cudaArrayDefault"/> with <paramref name="numLevels"/> clamped to the valid chain length.</summary>
    /// <remarks>
    /// <para>Level <c>L</c> halves non-layer dimensions with <c>max(1, size &gt;&gt; L)</c> while keeping zeros zero and preserving layer or face counts.</para>
    /// <para>Result: exact level dimensions and clamping to <c>1 .. 1 + floor(log2(maxSpatialExtent))</c>.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocMipmappedArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocMipmappedArray")]
    public static void cudaMallocMipmappedArray(
        out cudaMipmappedArray_t mipmappedArray,
        ref readonly cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint numLevels) =>
        cudaMallocMipmappedArray(out mipmappedArray, in desc, extent, numLevels, cudaArrayDefault);

    /// <summary>Allocates a zero-filled CUDA mipmapped array with <paramref name="numLevels"/> clamped to the valid chain length.</summary>
    /// <remarks>
    /// <para>Level <c>L</c> halves non-layer dimensions with <c>max(1, size &gt;&gt; L)</c> while keeping zeros zero and preserving layer or face counts.</para>
    /// <para>Result: exact level dimensions and clamping to <c>1 .. 1 + floor(log2(maxSpatialExtent))</c>; sparse mipmapped arrays follow Vulkan 1.4 standard 64 KiB tile shapes and single mip tail rules.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocMipmappedArray</c>; Khronos Vulkan 1.4, "Standard Sparse Image Block Shapes".</para>
    /// </remarks>
    [CudaName("cudaMallocMipmappedArray")]
    public static unsafe void cudaMallocMipmappedArray(
        out cudaMipmappedArray_t mipmappedArray,
        ref readonly cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint numLevels,
        uint flags)
    {
        TextureValidation.ValidateChannelDesc(desc, nameof(desc), out var elementSize, out var componentCount);
        TextureValidation.ValidateArrayFlags(flags, nameof(flags));
        TextureValidation.ValidateArrayExtent(extent, flags, desc.f, nameof(extent));
        if (TextureValidation.IsMultiPlanar(desc.f))
        {
            throw new ArgumentException("Multi-planar mipmapped arrays are not supported.", nameof(desc));
        }

        var levelCount = TextureValidation.ComputeLevelCount(extent, flags, numLevels);
        var layout = ComputeMipmapLayout(extent, desc.f, flags, elementSize, levelCount);
        var isSparse = (flags & cudaArraySparse) != 0;
        var sparseProps = isSparse
            ? SparseResidency.ComputeMipmappedProperties(layout.Extents, layout.Bytes, flags, elementSize)
            : default;
        var data = (byte*)NativeMemory.AllocZeroed(layout.TotalBytes);
        var levelEntries = BuildMipmapEntries(data, desc, flags, elementSize, componentCount, layout, isSparse, sparseProps);
        mipmappedArray = TextureRegistry.AddMipmappedArray(
            data,
            desc,
            extent,
            flags,
            elementSize,
            componentCount,
            levelEntries,
            sparseProps);
    }

    /// <summary>Retrieves a plane sub-array from a multi-planar CUDA array without copying memory.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> naming <paramref name="planeIdx"/> for non-planar arrays or out-of-range plane indices.</para>
    /// <para>Result: exact plane handle sharing the parent array's memory; plane order for planar formats is Y, U, V.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaArrayGetPlane</c>; Khronos Vulkan 1.4, multi-planar formats.</para>
    /// </remarks>
    [CudaName("cudaArrayGetPlane")]
    public static void cudaArrayGetPlane(out cudaArray_t pPlaneArray, cudaArray_t hArray, uint planeIdx)
    {
        var entry = TextureRegistry.GetArray(hArray.Handle);
        if (!entry.IsMultiPlanar || planeIdx >= (uint)entry.Planes.Length)
        {
            throw new ArgumentException("Plane index is out of range or array is not multi-planar.", nameof(planeIdx));
        }

        pPlaneArray = entry.Planes[planeIdx];
    }

    /// <summary>Retrieves the channel format descriptor stored for <paramref name="array"/>.</summary>
    /// <remarks>
    /// <para>Result: exact snapshot of the descriptor supplied at array creation.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaGetChannelDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaGetChannelDesc")]
    public static void cudaGetChannelDesc(out cudaChannelFormatDesc desc, cudaArray_t array) =>
        desc = TextureRegistry.GetArray(array.Handle).Desc;

    /// <summary>Retrieves the channel descriptor, creation extent, and flags of <paramref name="array"/>.</summary>
    /// <remarks>
    /// <para>Unused extent dimensions are returned as 0, matching creation.</para>
    /// <para>Result: exact values supplied at array creation.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaArrayGetInfo</c>.</para>
    /// </remarks>
    [CudaName("cudaArrayGetInfo")]
    public static void cudaArrayGetInfo(
        out cudaChannelFormatDesc desc,
        out cudaExtent extent,
        out uint flags,
        cudaArray_t array)
    {
        var entry = TextureRegistry.GetArray(array.Handle);
        desc = entry.Desc;
        extent = entry.Extent;
        flags = entry.Flags;
    }

    /// <summary>Retrieves the sparse tile and mip-tail properties of a sparse CUDA array.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for non-sparse arrays or mipmap level arrays.</para>
    /// <para>Result: exact properties using Vulkan 1.4 standard 64 KiB block shapes (CUDA leaves tile shapes device-dependent).</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaArrayGetSparseProperties</c>; Khronos Vulkan 1.4, "Standard Sparse Image Block Shapes".</para>
    /// </remarks>
    [CudaName("cudaArrayGetSparseProperties")]
    public static void cudaArrayGetSparseProperties(
        out cudaArraySparseProperties sparseProperties,
        cudaArray_t array)
    {
        var entry = TextureRegistry.GetArray(array.Handle);
        if (!entry.IsSparse || !entry.OwnsMemory)
        {
            throw new ArgumentException("Array is not a standalone sparse CUDA array.", nameof(array));
        }

        sparseProperties = entry.SparseProperties;
    }

    /// <summary>Retrieves the sparse tile and mip-tail properties of a sparse CUDA mipmapped array.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for non-sparse mipmapped arrays.</para>
    /// <para>Result: exact properties using Vulkan 1.4 standard 64 KiB block shapes and a single combined mip tail.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMipmappedArrayGetSparseProperties</c>; Khronos Vulkan 1.4, "Standard Sparse Image Block Shapes".</para>
    /// </remarks>
    [CudaName("cudaMipmappedArrayGetSparseProperties")]
    public static void cudaMipmappedArrayGetSparseProperties(
        out cudaArraySparseProperties sparseProperties,
        cudaMipmappedArray_t mipmappedArray)
    {
        var entry = TextureRegistry.GetMipmappedArray(mipmappedArray.Handle);
        if (!entry.IsSparse)
        {
            throw new ArgumentException("Mipmapped array was not allocated with cudaArraySparse.", nameof(mipmappedArray));
        }

        sparseProperties = entry.SparseProperties;
    }

    /// <summary>Maps or unmaps tiles and mip tails of sparse CUDA arrays synchronously in call order.</summary>
    /// <remarks>
    /// <para>All entries are validated before any residency changes. <c>memHandle</c>, <c>offset</c>, and <c>deviceBitMask</c> are ignored. Errors throw <see cref="ArgumentException"/> naming <paramref name="mapInfoList"/>.</para>
    /// <para>Result: exact per-tile residency update; unmapped regions read zero and drop writes.</para>
    /// <para>Source: CUDA Driver API, "Virtual Memory Management", <c>cuMemMapArrayAsync</c>; Khronos Vulkan 1.4, <c>residencyNonResidentStrict</c>.</para>
    /// </remarks>
    [CudaName("cuMemMapArrayAsync")]
    public static unsafe void cuMemMapArrayAsync(
        CUarrayMapInfo* mapInfoList,
        uint count,
        cudaStream_t hStream)
    {
        _ = hStream;
        SparseResidency.ApplyMapOperations(mapInfoList, count, nameof(mapInfoList));
    }

    /// <summary>Retrieves the <see cref="cudaArray_t"/> handle for mipmap level <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ObjectDisposedException"/> if <paramref name="mipmappedArray"/> is <see langword="default"/> or freed, and <see cref="ArgumentException"/> if <paramref name="level"/> is out of range.</para>
    /// <para>Result: exact level handle referencing the mipmapped array's memory without copying.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaGetMipmappedArrayLevel</c>.</para>
    /// </remarks>
    [CudaName("cudaGetMipmappedArrayLevel")]
    public static void cudaGetMipmappedArrayLevel(
        out cudaArray_t levelArray,
        cudaMipmappedArray_t mipmappedArray,
        uint level)
    {
        var entry = TextureRegistry.GetMipmappedArray(mipmappedArray.Handle);
        if (level >= entry.LevelCount)
        {
            throw new ArgumentException("Mipmap level is outside the allocated level count.", nameof(level));
        }

        levelArray = entry.Levels[level];
    }

    /// <summary>Frees a CUDA array previously allocated by <see cref="cudaMallocArray(out cudaArray_t, ref readonly cudaChannelFormatDesc, nuint)"/> or <see cref="cudaMalloc3DArray(out cudaArray_t, ref readonly cudaChannelFormatDesc, cudaExtent)"/>.</summary>
    /// <remarks>
    /// <para>Freeing <see langword="default"/> does nothing; freeing an already-freed array throws <see cref="ObjectDisposedException"/>.</para>
    /// <para>Result: exact handle invalidation and native memory release.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaFreeArray</c>.</para>
    /// </remarks>
    [CudaName("cudaFreeArray")]
    public static void cudaFreeArray(cudaArray_t array) =>
        TextureRegistry.FreeArray(array.Handle, nameof(array));

    /// <summary>Frees a CUDA mipmapped array and invalidates all of its level array handles.</summary>
    /// <remarks>
    /// <para>Freeing <see langword="default"/> does nothing; freeing an already-freed mipmapped array throws <see cref="ObjectDisposedException"/>.</para>
    /// <para>Result: exact handle invalidation and native memory release.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaFreeMipmappedArray</c>.</para>
    /// </remarks>
    [CudaName("cudaFreeMipmappedArray")]
    public static void cudaFreeMipmappedArray(cudaMipmappedArray_t mipmappedArray) =>
        TextureRegistry.FreeMipmappedArray(mipmappedArray.Handle);

    /// <summary>Copies a 2D byte region from pitched memory into a CUDA array.</summary>
    /// <remarks>
    /// <para><paramref name="wOffset"/> and <paramref name="width"/> are in bytes; <paramref name="hOffset"/> and <paramref name="height"/> are in rows. Out-of-bounds copies throw <see cref="ArgumentException"/> without modifying <paramref name="dst"/>.</para>
    /// <para>Result: exact byte-for-byte copy; all valid <see cref="cudaMemcpyKind"/> values operate in the unified host-process address space.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy2DToArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy2DToArray")]
    public static unsafe void cudaMemcpy2DToArray(
        cudaArray_t dst,
        nuint wOffset,
        nuint hOffset,
        void* src,
        nuint spitch,
        nuint width,
        nuint height,
        cudaMemcpyKind kind) =>
        TextureCopy.Copy2DToArray(
            dst,
            wOffset,
            hOffset,
            src,
            spitch,
            width,
            height,
            kind,
            nameof(dst),
            nameof(width),
            nameof(height),
            nameof(spitch),
            nameof(src),
            nameof(kind));

    /// <summary>Copies a 2D byte region from a CUDA array into pitched memory.</summary>
    /// <remarks>
    /// <para><paramref name="wOffset"/> and <paramref name="width"/> are in bytes; <paramref name="hOffset"/> and <paramref name="height"/> are in rows. Out-of-bounds copies throw <see cref="ArgumentException"/> without modifying <paramref name="dst"/>.</para>
    /// <para>Result: exact byte-for-byte copy; all valid <see cref="cudaMemcpyKind"/> values operate in the unified host-process address space.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy2DFromArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy2DFromArray")]
    public static unsafe void cudaMemcpy2DFromArray(
        void* dst,
        nuint dpitch,
        cudaArray_t src,
        nuint wOffset,
        nuint hOffset,
        nuint width,
        nuint height,
        cudaMemcpyKind kind) =>
        TextureCopy.Copy2DFromArray(
            dst,
            dpitch,
            src,
            wOffset,
            hOffset,
            width,
            height,
            kind,
            nameof(src),
            nameof(width),
            nameof(height),
            nameof(dpitch),
            nameof(dst),
            nameof(kind));

    /// <summary>Copies a 2D byte region between two CUDA arrays, handling overlapping regions as if through a buffer.</summary>
    /// <remarks>
    /// <para>Both regions are validated before copying. Offsets and widths are in bytes; heights are in storage rows.</para>
    /// <para>Result: exact byte-for-byte copy; unmapped sparse source bytes read zero and unmapped destination writes are dropped.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy2DArrayToArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy2DArrayToArray")]
    public static void cudaMemcpy2DArrayToArray(
        cudaArray_t dst,
        nuint wOffsetDst,
        nuint hOffsetDst,
        cudaArray_t src,
        nuint wOffsetSrc,
        nuint hOffsetSrc,
        nuint width,
        nuint height,
        cudaMemcpyKind kind = cudaMemcpyKind.cudaMemcpyDeviceToDevice) =>
        TextureCopy.Copy2DArrayToArray(
            dst,
            wOffsetDst,
            hOffsetDst,
            src,
            wOffsetSrc,
            hOffsetSrc,
            width,
            height,
            kind,
            nameof(dst),
            nameof(src),
            nameof(width),
            nameof(height),
            nameof(kind));

    /// <summary>Copies a 2D byte region from pitched memory into a CUDA array synchronously in call order.</summary>
    /// <remarks>
    /// <para>Result: exact byte-for-byte copy identical to <see cref="cudaMemcpy2DToArray"/>.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy2DToArrayAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy2DToArrayAsync")]
    public static unsafe void cudaMemcpy2DToArrayAsync(
        cudaArray_t dst,
        nuint wOffset,
        nuint hOffset,
        void* src,
        nuint spitch,
        nuint width,
        nuint height,
        cudaMemcpyKind kind,
        cudaStream_t stream = default)
    {
        _ = stream;
        cudaMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width, height, kind);
    }

    /// <summary>Copies a 2D byte region from a CUDA array into pitched memory synchronously in call order.</summary>
    /// <remarks>
    /// <para>Result: exact byte-for-byte copy identical to <see cref="cudaMemcpy2DFromArray"/>.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy2DFromArrayAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy2DFromArrayAsync")]
    public static unsafe void cudaMemcpy2DFromArrayAsync(
        void* dst,
        nuint dpitch,
        cudaArray_t src,
        nuint wOffset,
        nuint hOffset,
        nuint width,
        nuint height,
        cudaMemcpyKind kind,
        cudaStream_t stream = default)
    {
        _ = stream;
        cudaMemcpy2DFromArray(dst, dpitch, src, wOffset, hOffset, width, height, kind);
    }

    /// <summary>Copies a 3D region between CUDA arrays and/or pitched memory buffers.</summary>
    /// <remarks>
    /// <para>When an array participates, <c>extent.width</c> and array <c>pos.x</c> are in elements; pitched-pointer <c>pos.x</c> is in bytes. Invalid regions throw <see cref="ArgumentException"/> without copying any bytes.</para>
    /// <para>Result: exact byte-for-byte copy.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy3D</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy3D")]
    public static void cudaMemcpy3D(ref readonly cudaMemcpy3DParms p) =>
        TextureCopy.Copy3D(p, nameof(p));

    /// <summary>Copies a 3D region between CUDA arrays and/or pitched memory buffers synchronously in call order.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> on invalid copy bounds.</para>
    /// <para>Result: exact byte-for-byte copy returning 0 (<c>cudaSuccess</c>).</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy3DAsync</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy3DAsync")]
    public static int cudaMemcpy3DAsync(ref readonly cudaMemcpy3DParms p, cudaStream_t stream = default)
    {
        _ = stream;
        TextureCopy.Copy3D(p, nameof(p));
        return 0;
    }

    /// <summary>Allocates pitched memory from the device heap with row pitch rounded up to 64 bytes.</summary>
    /// <remarks>
    /// <para>CUDA leaves pitch alignment to the device; this library rounds <paramref name="width"/> up to a multiple of 64 bytes (AMD HIP uses 256 bytes). Free the returned pointer with <see cref="cudaFree"/>.</para>
    /// <para>Result: exact 64-byte-aligned pitch; zero width or height sets <paramref name="devPtr"/> to null and <paramref name="pitch"/> to 0.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocPitch</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocPitch")]
    public static unsafe void cudaMallocPitch(out void* devPtr, out nuint pitch, nuint width, nuint height)
    {
        if (width == 0 || height == 0)
        {
            devPtr = null;
            pitch = 0;
            return;
        }

        if (width > nuint.MaxValue - (PitchAlignment - 1))
        {
            throw new ArgumentException("Pitched allocation width overflows addressable memory.", nameof(width));
        }

        pitch = (width + (PitchAlignment - 1)) & ~(PitchAlignment - 1);
        if (height > nuint.MaxValue / pitch)
        {
            throw new ArgumentException("Pitched allocation size overflows addressable memory.", nameof(height));
        }

        var address = DeviceHeap.Allocate(pitch * height, PitchAlignment);
        if (address == 0)
        {
            throw new InvalidOperationException("The device heap does not have enough free bytes.");
        }

        devPtr = (void*)address;
    }

    /// <summary>Frees a pointer allocated from the device heap (such as by <see cref="cudaMallocPitch"/>).</summary>
    /// <remarks>
    /// <para>Passing <see langword="null"/> returns 0 without effect; invalid or duplicate frees return 1 (<c>cudaErrorInvalidValue</c>).</para>
    /// <para>Result: exact return codes 0 (<c>cudaSuccess</c>) or 1 (<c>cudaErrorInvalidValue</c>).</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaFree</c>.</para>
    /// </remarks>
    [CudaName("cudaFree")]
    public static unsafe int cudaFree(void* devPtr)
    {
        if ((nuint)devPtr == 0)
        {
            return 0;
        }

        try
        {
            DeviceHeap.Free((nuint)devPtr);
            return 0;
        }
        catch (InvalidOperationException)
        {
            return 1;
        }
    }

    /// <summary>Constructs a <see cref="cudaExtent"/> from width, height, and depth.</summary>
    /// <remarks>
    /// <para>Result: exact field assignment.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>make_cudaExtent</c>.</para>
    /// </remarks>
    [CudaName("make_cudaExtent")]
    public static cudaExtent make_cudaExtent(nuint w, nuint h, nuint d) =>
        new() { width = w, height = h, depth = d };

    /// <summary>Constructs a <see cref="cudaPos"/> from x, y, and z offsets.</summary>
    /// <remarks>
    /// <para>Result: exact field assignment.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>make_cudaPos</c>.</para>
    /// </remarks>
    [CudaName("make_cudaPos")]
    public static cudaPos make_cudaPos(nuint x, nuint y, nuint z) =>
        new() { x = x, y = y, z = z };

    /// <summary>Constructs a <see cref="cudaPitchedPtr"/> from pointer, byte pitch, logical width, and logical height.</summary>
    /// <remarks>
    /// <para>Result: exact field assignment.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>make_cudaPitchedPtr</c>.</para>
    /// </remarks>
    [CudaName("make_cudaPitchedPtr")]
    public static unsafe cudaPitchedPtr make_cudaPitchedPtr(void* d, nuint p, nuint xsz, nuint ysz) =>
        new() { ptr = d, pitch = p, xsize = xsz, ysize = ysz };

    /// <summary>Creates a texture object referencing the backing resource and holding a snapshot of the descriptors.</summary>
    /// <remarks>
    /// <para>Subsequent mutations of the caller's descriptors have no effect, while updates to the backing memory remain visible. When <paramref name="pResViewDesc"/> is non-null, it must point to a <see cref="cudaResourceViewDesc"/> reinterpreting or narrowing an array or mipmapped array resource.</para>
    /// <para>Result: exact descriptor snapshot rules (<c>maxAnisotropy</c> clamped to 1..16; non-linear unnormalized <c>Wrap</c>/<c>Mirror</c> turned into <c>Clamp</c>; mipmapped resources require <c>normalizedCoords != 0</c>; multi-planar parents and <c>Packed422</c> throw <see cref="NotSupportedException"/>).</para>
    /// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaCreateTextureObject</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateTextureObject")]
    public static unsafe void cudaCreateTextureObject(
        out cudaTextureObject_t pTexObject,
        ref readonly cudaResourceDesc pResDesc,
        ref readonly cudaTextureDesc pTexDesc,
        void* pResViewDesc = null)
    {
        ResolveTextureResource(
            pResDesc,
            out var channelDesc,
            out var arrayEntry,
            out var mipmappedEntry,
            out var elementSize,
            out var componentCount);
        var hasView = pResViewDesc is not null;
        var viewDesc = default(cudaResourceViewDesc);
        var isBcView = false;
        if (hasView)
        {
            NativeMemory.Copy(pResViewDesc, &viewDesc, (nuint)sizeof(cudaResourceViewDesc));
            ResourceViewValidation.ValidateAndResolve(
                pResDesc.resType,
                arrayEntry,
                mipmappedEntry,
                viewDesc,
                nameof(pResViewDesc),
                out channelDesc,
                out elementSize,
                out componentCount,
                out isBcView);
        }

        if (TextureValidation.IsMultiPlanar(channelDesc.f) || TextureValidation.IsPacked422(channelDesc.f))
        {
            throw new NotSupportedException($"Channel format kind '{channelDesc.f}' is not supported for direct texture object access.");
        }

        var storedTexDesc = TextureValidation.ValidateAndNormalizeTextureDesc(
            pResDesc.resType,
            channelDesc,
            pTexDesc,
            nameof(pTexDesc));
        var entry = new TextureObjectEntry(
            pResDesc,
            storedTexDesc,
            channelDesc,
            arrayEntry,
            mipmappedEntry,
            elementSize,
            componentCount,
            hasView,
            viewDesc,
            isBcView);
        pTexObject = TextureRegistry.AddTextureObject(entry);
    }

    /// <summary>Retrieves the snapshot of <see cref="cudaResourceDesc"/> captured when <paramref name="texObject"/> was created.</summary>
    /// <remarks>
    /// <para>Result: exact descriptor snapshot saved at creation.</para>
    /// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaGetTextureObjectResourceDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaGetTextureObjectResourceDesc")]
    public static void cudaGetTextureObjectResourceDesc(out cudaResourceDesc pResDesc, cudaTextureObject_t texObject) =>
        pResDesc = TextureRegistry.GetTextureObject(texObject.Handle).ResourceDesc;

    /// <summary>Retrieves the snapshot of <see cref="cudaTextureDesc"/> captured when <paramref name="texObject"/> was created.</summary>
    /// <remarks>
    /// <para>Result: exact normalized descriptor snapshot saved at creation.</para>
    /// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaGetTextureObjectTextureDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaGetTextureObjectTextureDesc")]
    public static void cudaGetTextureObjectTextureDesc(out cudaTextureDesc pTexDesc, cudaTextureObject_t texObject) =>
        pTexDesc = TextureRegistry.GetTextureObject(texObject.Handle).TextureDesc;

    /// <summary>Retrieves the snapshot of <see cref="cudaResourceViewDesc"/> captured when <paramref name="texObject"/> was created.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> naming <paramref name="texObject"/> if no resource view descriptor was provided at creation.</para>
    /// <para>Result: exact descriptor snapshot saved at creation.</para>
    /// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaGetTextureObjectResourceViewDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaGetTextureObjectResourceViewDesc")]
    public static void cudaGetTextureObjectResourceViewDesc(
        out cudaResourceViewDesc pResViewDesc,
        cudaTextureObject_t texObject)
    {
        var entry = TextureRegistry.GetTextureObject(texObject.Handle);
        if (!entry.HasResourceViewDesc)
        {
            throw new ArgumentException("Texture object was not created with a resource view descriptor.", nameof(texObject));
        }

        pResViewDesc = entry.ResourceViewDesc;
    }

    /// <summary>Destroys a texture object handle created by <see cref="cudaCreateTextureObject"/>.</summary>
    /// <remarks>
    /// <para>Destroying <see langword="default"/> does nothing; destroying twice throws <see cref="ObjectDisposedException"/>.</para>
    /// <para>Result: exact handle invalidation without freeing the underlying array or memory.</para>
    /// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaDestroyTextureObject</c>.</para>
    /// </remarks>
    [CudaName("cudaDestroyTextureObject")]
    public static void cudaDestroyTextureObject(cudaTextureObject_t texObject) =>
        TextureRegistry.DestroyTextureObject(texObject.Handle);

    /// <summary>Creates a surface object bound to a CUDA array allocated with <see cref="cudaArraySurfaceLoadStore"/>.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ObjectDisposedException"/> if the array is <see langword="default"/> or freed, <see cref="ArgumentException"/> for non-array, non-surface, or block-compressed arrays, and <see cref="NotSupportedException"/> for multi-planar parents or <c>Packed422</c>.</para>
    /// <para>Result: exact handle creation referencing the array's memory without copying.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management", <c>cudaCreateSurfaceObject</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateSurfaceObject")]
    public static void cudaCreateSurfaceObject(out cudaSurfaceObject_t pSurfObject, ref readonly cudaResourceDesc pResDesc)
    {
        if (pResDesc.resType != cudaResourceType.cudaResourceTypeArray)
        {
            throw new ArgumentException("Surface objects require a CUDA array resource.", nameof(pResDesc));
        }

        var arrayEntry = TextureRegistry.GetArray(pResDesc.res.array.array.Handle);
        if ((arrayEntry.Flags & cudaArraySurfaceLoadStore) == 0)
        {
            throw new ArgumentException("Surface objects require an array created with cudaArraySurfaceLoadStore.", nameof(pResDesc));
        }

        if (arrayEntry.IsBlockCompressed)
        {
            throw new ArgumentException("Surface objects are not supported on block-compressed arrays.", nameof(pResDesc));
        }

        if (arrayEntry.IsMultiPlanar || TextureValidation.IsPacked422(arrayEntry.Desc.f))
        {
            throw new NotSupportedException($"Channel format kind '{arrayEntry.Desc.f}' is not supported for surface object access.");
        }

        pSurfObject = TextureRegistry.AddSurfaceObject(new SurfaceObjectEntry(pResDesc, arrayEntry));
    }

    /// <summary>Retrieves the snapshot of <see cref="cudaResourceDesc"/> captured when <paramref name="surfObject"/> was created.</summary>
    /// <remarks>
    /// <para>Result: exact descriptor snapshot saved at creation.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management", <c>cudaGetSurfaceObjectResourceDesc</c>.</para>
    /// </remarks>
    [CudaName("cudaGetSurfaceObjectResourceDesc")]
    public static void cudaGetSurfaceObjectResourceDesc(out cudaResourceDesc pResDesc, cudaSurfaceObject_t surfObject) =>
        pResDesc = TextureRegistry.GetSurfaceObject(surfObject.Handle).ResourceDesc;

    /// <summary>Destroys a surface object handle created by <see cref="cudaCreateSurfaceObject"/>.</summary>
    /// <remarks>
    /// <para>Destroying <see langword="default"/> does nothing; destroying twice throws <see cref="ObjectDisposedException"/>.</para>
    /// <para>Result: exact handle invalidation without freeing the underlying array.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management", <c>cudaDestroySurfaceObject</c>.</para>
    /// </remarks>
    [CudaName("cudaDestroySurfaceObject")]
    public static void cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) =>
        TextureRegistry.DestroySurfaceObject(surfObject.Handle);

    private static unsafe cudaArray_t AllocateCudaArray(
        cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags,
        string extentParamName)
    {
        TextureValidation.ValidateChannelDesc(desc, nameof(desc), out var elementSize, out var componentCount);
        TextureValidation.ValidateArrayFlags(flags, nameof(flags));
        TextureValidation.ValidateArrayExtent(extent, flags, desc.f, extentParamName);
        if (TextureValidation.IsMultiPlanar(desc.f))
        {
            return AllocateMultiPlanarArray(desc, extent, flags, elementSize, componentCount, extentParamName);
        }

        var totalBytes = TextureValidation.ComputeArrayStorage(
            extent,
            desc.f,
            elementSize,
            extentParamName,
            out var rowPitchBytes,
            out var storageRows,
            out var blockBytes);
        var isSparse = (flags & cudaArraySparse) != 0;
        var sparseProps = isSparse
            ? SparseResidency.ComputeSingleArrayProperties(extent, flags, elementSize, totalBytes)
            : default;
        var data = (byte*)NativeMemory.AllocZeroed(totalBytes);
        try
        {
            var entry = new TextureArrayEntry(
                data,
                true,
                desc,
                extent,
                flags,
                elementSize,
                componentCount,
                rowPitchBytes,
                storageRows,
                blockBytes);
            if (isSparse)
            {
                entry.SparseProperties = sparseProps;
                entry.Sparse = new SparseResidency(entry, sparseProps.tileExtent);
            }

            return TextureRegistry.AddArray(entry);
        }
        catch
        {
            NativeMemory.Free(data);
            throw;
        }
    }

    private static unsafe cudaArray_t AllocateMultiPlanarArray(
        cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags,
        nuint elementSize,
        int componentCount,
        string extentParamName)
    {
        var specs = TextureValidation.ComputePlanarLayout(
            desc,
            extent,
            extentParamName,
            out var totalBytes,
            out var parentRowPitchBytes,
            out var parentStorageRows);
        var data = (byte*)NativeMemory.AllocZeroed(totalBytes);
        var parent = new TextureArrayEntry(
            data,
            true,
            desc,
            extent,
            flags,
            elementSize,
            componentCount,
            parentRowPitchBytes,
            parentStorageRows,
            0);
        var planeEntries = new TextureArrayEntry[specs.Length];
        for (var i = 0; i < specs.Length; i++)
        {
            var spec = specs[i];
            // UGG override: UGG7001
            // Why: semi-planar chroma planes have 2 interleaved channels (U and V) while luma and planar chroma planes have 1.
            var yBits = spec.Channels >= 2 ? spec.BitsPerChannel : 0;
            var planeDesc = new cudaChannelFormatDesc
            {
                x = spec.BitsPerChannel,
                y = yBits,
                f = cudaChannelFormatKind.cudaChannelFormatKindUnsigned,
            };
            var planeExtent = new cudaExtent { width = spec.Width, height = spec.Height, depth = 0 };
            planeEntries[i] = new TextureArrayEntry(
                data + spec.OffsetBytes,
                false,
                planeDesc,
                planeExtent,
                flags,
                spec.ElementSize,
                spec.Channels,
                spec.RowPitchBytes,
                spec.Height,
                0);
        }

        return TextureRegistry.AddMultiPlanarArray(parent, planeEntries);
    }

    private static MipmapLayout ComputeMipmapLayout(
        cudaExtent extent,
        cudaChannelFormatKind kind,
        uint flags,
        nuint elementSize,
        uint levelCount)
    {
        var extents = new cudaExtent[levelCount];
        var offsets = new nuint[levelCount];
        var bytes = new nuint[levelCount];
        var rowPitches = new nuint[levelCount];
        var storageRows = new nuint[levelCount];
        var blockBytes = new nuint[levelCount];
        nuint totalBytes = 0;
        for (var i = 0; i < extents.Length; i++)
        {
            extents[i] = TextureValidation.ComputeLevelExtent(extent, flags, i);
            var levelBytes = TextureValidation.ComputeArrayStorage(
                extents[i],
                kind,
                elementSize,
                nameof(extent),
                out rowPitches[i],
                out storageRows[i],
                out blockBytes[i]);
            if (levelBytes > nuint.MaxValue - totalBytes)
            {
                throw new ArgumentException("Mipmapped array size overflows addressable memory.", nameof(extent));
            }

            offsets[i] = totalBytes;
            bytes[i] = levelBytes;
            totalBytes += levelBytes;
        }

        return new MipmapLayout(extents, offsets, bytes, rowPitches, storageRows, blockBytes, totalBytes);
    }

    private static unsafe TextureArrayEntry[] BuildMipmapEntries(
        byte* data,
        cudaChannelFormatDesc desc,
        uint flags,
        nuint elementSize,
        int componentCount,
        MipmapLayout layout,
        bool isSparse,
        cudaArraySparseProperties sparseProps)
    {
        var entries = new TextureArrayEntry[layout.Extents.Length];
        for (var i = 0; i < entries.Length; i++)
        {
            entries[i] = new TextureArrayEntry(
                data + layout.Offsets[i],
                false,
                desc,
                layout.Extents[i],
                flags,
                elementSize,
                componentCount,
                layout.RowPitches[i],
                layout.StorageRows[i],
                layout.BlockBytes[i]);
            if (isSparse)
            {
                entries[i].SparseProperties = sparseProps;
                entries[i].Sparse = new SparseResidency(entries[i], sparseProps.tileExtent);
            }
        }

        return entries;
    }

    private readonly record struct MipmapLayout(
        cudaExtent[] Extents,
        nuint[] Offsets,
        nuint[] Bytes,
        nuint[] RowPitches,
        nuint[] StorageRows,
        nuint[] BlockBytes,
        nuint TotalBytes);

    private static cudaChannelFormatDesc CreateWideChannelDesc<T>()
    {
        if (typeof(T) == typeof(short) || typeof(T) == typeof(short1))
        {
            return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(short2))
        {
            return cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(short4))
        {
            return cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(ushort) || typeof(T) == typeof(ushort1))
        {
            return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        if (typeof(T) == typeof(ushort2))
        {
            return cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        if (typeof(T) == typeof(ushort4))
        {
            return cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        return CreateWordAndFloatChannelDesc<T>();
    }

    private static cudaChannelFormatDesc CreateWordAndFloatChannelDesc<T>()
    {
        if (typeof(T) == typeof(int) || typeof(T) == typeof(int1))
        {
            return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(int2))
        {
            return cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(int4))
        {
            return cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKind.cudaChannelFormatKindSigned);
        }

        if (typeof(T) == typeof(uint) || typeof(T) == typeof(uint1))
        {
            return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        if (typeof(T) == typeof(uint2))
        {
            return cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        if (typeof(T) == typeof(uint4))
        {
            return cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        }

        return CreateFloatChannelDesc<T>();
    }

    private static cudaChannelFormatDesc CreateFloatChannelDesc<T>()
    {
        if (typeof(T) == typeof(float) || typeof(T) == typeof(float1))
        {
            return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);
        }

        if (typeof(T) == typeof(float2))
        {
            return cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);
        }

        if (typeof(T) == typeof(float4))
        {
            return cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKind.cudaChannelFormatKindFloat);
        }

        if (typeof(T) == typeof(Half))
        {
            return cudaCreateChannelDesc(16, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);
        }

        if (typeof(T) == typeof(Half2))
        {
            return cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindFloat);
        }

        throw new NotSupportedException($"Unsupported channel descriptor type '{typeof(T).Name}'.");
    }

    private static unsafe void ResolveTextureResource(
        cudaResourceDesc pResDesc,
        out cudaChannelFormatDesc channelDesc,
        out TextureArrayEntry? arrayEntry,
        out MipmappedArrayEntry? mipmappedEntry,
        out nuint elementSize,
        out int componentCount)
    {
        arrayEntry = null;
        mipmappedEntry = null;
        switch (pResDesc.resType)
        {
            case cudaResourceType.cudaResourceTypeArray:
                arrayEntry = TextureRegistry.GetArray(pResDesc.res.array.array.Handle);
                channelDesc = arrayEntry.Desc;
                elementSize = arrayEntry.ElementSize;
                componentCount = arrayEntry.ComponentCount;
                return;
            case cudaResourceType.cudaResourceTypeMipmappedArray:
                mipmappedEntry = TextureRegistry.GetMipmappedArray(pResDesc.res.mipmap.mipmap.Handle);
                channelDesc = mipmappedEntry.Desc;
                elementSize = mipmappedEntry.ElementSize;
                componentCount = mipmappedEntry.ComponentCount;
                return;
            case cudaResourceType.cudaResourceTypeLinear:
                if ((nuint)pResDesc.res.linear.devPtr == 0)
                {
                    throw new ArgumentException("Linear resource device pointer cannot be null.", nameof(pResDesc));
                }

                TextureValidation.ValidateChannelDesc(pResDesc.res.linear.desc, nameof(pResDesc), out elementSize, out componentCount);
                channelDesc = pResDesc.res.linear.desc;
                return;
            case cudaResourceType.cudaResourceTypePitch2D:
                ValidatePitch2DResource(pResDesc.res.pitch2D, nameof(pResDesc), out elementSize, out componentCount);
                channelDesc = pResDesc.res.pitch2D.desc;
                return;
            default:
                throw new ArgumentException("Invalid resource type.", nameof(pResDesc));
        }
    }

    private static unsafe void ValidatePitch2DResource(
        cudaResourcePitch2D pitch2D,
        string paramName,
        out nuint elementSize,
        out int componentCount)
    {
        if ((nuint)pitch2D.devPtr == 0)
        {
            throw new ArgumentException("Pitch2D resource device pointer cannot be null.", paramName);
        }

        TextureValidation.ValidateChannelDesc(pitch2D.desc, paramName, out elementSize, out componentCount);
        if (pitch2D.width == 0 || pitch2D.height == 0)
        {
            throw new ArgumentException("Pitch2D resource dimensions must be greater than zero.", paramName);
        }

        if (elementSize > nuint.MaxValue / pitch2D.width)
        {
            throw new ArgumentException("Pitch2D row width overflows addressable memory.", paramName);
        }

        if (pitch2D.pitchInBytes < pitch2D.width * elementSize)
        {
            throw new ArgumentException("Pitch2D pitchInBytes is smaller than row width in bytes.", paramName);
        }
    }
}
