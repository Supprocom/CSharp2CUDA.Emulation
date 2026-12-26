using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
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

    /// <summary>Allocates a zero-filled 1D or 2D CUDA array backed by native memory with unpadded rows.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors, flags, or dimensions.</para>
    /// <para>Result: exact densely packed row-major layout with x varying fastest; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocArray")]
    public static unsafe void cudaMallocArray(
        out cudaArray_t array,
        in cudaChannelFormatDesc desc,
        nuint width,
        nuint height = 0,
        uint flags = 0)
    {
        TextureValidation.ValidateChannelDesc(in desc, nameof(desc), out var elementSize, out var componentCount);
        TextureValidation.ValidateArrayFlags(flags, nameof(flags));
        var extent = make_cudaExtent(width, height, 0);
        TextureValidation.ValidateArrayExtent(in extent, flags, nameof(width));
        var totalBytes = TextureValidation.ComputeArrayBytes(in extent, elementSize, nameof(width));
        var data = (byte*)NativeMemory.AllocZeroed(totalBytes);
        try
        {
            var entry = new TextureArrayEntry(data, true, desc, extent, flags, elementSize, componentCount);
            array = TextureRegistry.AddArray(entry);
        }
        catch
        {
            NativeMemory.Free(data);
            throw;
        }
    }

    /// <summary>Allocates a zero-filled 1D, 2D, 3D, layered, or cubemap CUDA array backed by native memory.</summary>
    /// <remarks>
    /// <para>Throws <see cref="ArgumentException"/> for invalid channel descriptors, flags, or array shapes.</para>
    /// <para>Result: exact densely packed layout with x fastest, then y, then z or layer; CUDA does not specify initial array contents.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMalloc3DArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMalloc3DArray")]
    public static unsafe void cudaMalloc3DArray(
        out cudaArray_t array,
        in cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint flags = 0)
    {
        TextureValidation.ValidateChannelDesc(in desc, nameof(desc), out var elementSize, out var componentCount);
        TextureValidation.ValidateArrayFlags(flags, nameof(flags));
        TextureValidation.ValidateArrayExtent(in extent, flags, nameof(extent));
        var totalBytes = TextureValidation.ComputeArrayBytes(in extent, elementSize, nameof(extent));
        var data = (byte*)NativeMemory.AllocZeroed(totalBytes);
        try
        {
            var entry = new TextureArrayEntry(data, true, desc, extent, flags, elementSize, componentCount);
            array = TextureRegistry.AddArray(entry);
        }
        catch
        {
            NativeMemory.Free(data);
            throw;
        }
    }

    /// <summary>Allocates a zero-filled CUDA mipmapped array with <paramref name="numLevels"/> clamped to the valid chain length.</summary>
    /// <remarks>
    /// <para>Level <c>L</c> halves non-layer dimensions with <c>max(1, size &gt;&gt; L)</c> while keeping zeros zero and preserving layer or face counts.</para>
    /// <para>Result: exact level dimensions and clamping to <c>1 .. 1 + floor(log2(maxSpatialExtent))</c>.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMallocMipmappedArray</c>.</para>
    /// </remarks>
    [CudaName("cudaMallocMipmappedArray")]
    public static unsafe void cudaMallocMipmappedArray(
        out cudaMipmappedArray_t mipmappedArray,
        in cudaChannelFormatDesc desc,
        cudaExtent extent,
        uint numLevels,
        uint flags = 0)
    {
        TextureValidation.ValidateChannelDesc(in desc, nameof(desc), out var elementSize, out var componentCount);
        TextureValidation.ValidateArrayFlags(flags, nameof(flags));
        TextureValidation.ValidateArrayExtent(in extent, flags, nameof(extent));
        var levelCount = TextureValidation.ComputeLevelCount(in extent, flags, numLevels);
        var levelExtents = new cudaExtent[levelCount];
        var levelOffsets = new nuint[levelCount];
        nuint totalBytes = 0;
        for (var i = 0; i < levelExtents.Length; i++)
        {
            levelExtents[i] = TextureValidation.ComputeLevelExtent(in extent, flags, i);
            var levelBytes = TextureValidation.ComputeArrayBytes(in levelExtents[i], elementSize, nameof(extent));
            if (levelBytes > nuint.MaxValue - totalBytes)
            {
                throw new ArgumentException("Mipmapped array size overflows addressable memory.", nameof(extent));
            }

            levelOffsets[i] = totalBytes;
            totalBytes += levelBytes;
        }

        var data = (byte*)NativeMemory.AllocZeroed(totalBytes);
        var levelEntries = new TextureArrayEntry[levelCount];
        for (var i = 0; i < levelEntries.Length; i++)
        {
            levelEntries[i] = new TextureArrayEntry(
                data + levelOffsets[i],
                false,
                desc,
                levelExtents[i],
                flags,
                elementSize,
                componentCount);
        }

        mipmappedArray = TextureRegistry.AddMipmappedArray(
            data,
            desc,
            extent,
            flags,
            elementSize,
            componentCount,
            levelEntries);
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

    /// <summary>Frees a CUDA array previously allocated by <see cref="cudaMallocArray"/> or <see cref="cudaMalloc3DArray"/>.</summary>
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
            nameof(width),
            nameof(height),
            nameof(dpitch),
            nameof(dst),
            nameof(kind));

    /// <summary>Copies a 3D region between CUDA arrays and/or pitched memory buffers.</summary>
    /// <remarks>
    /// <para>When an array participates, <c>extent.width</c> and array <c>pos.x</c> are in elements; pitched-pointer <c>pos.x</c> is in bytes. Invalid regions throw <see cref="ArgumentException"/> without copying any bytes.</para>
    /// <para>Result: exact byte-for-byte copy.</para>
    /// <para>Source: CUDA Runtime API, "Memory Management", <c>cudaMemcpy3D</c>.</para>
    /// </remarks>
    [CudaName("cudaMemcpy3D")]
    public static void cudaMemcpy3D(in cudaMemcpy3DParms p) =>
        TextureCopy.Copy3D(in p, nameof(p));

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
    /// <para>Subsequent mutations of the caller's descriptors have no effect, while updates to the backing memory remain visible. Non-null <paramref name="pResViewDesc"/> throws <see cref="NotSupportedException"/>.</para>
    /// <para>Result: exact descriptor snapshot rules (<c>maxAnisotropy</c> clamped to 1..16; non-linear unnormalized <c>Wrap</c>/<c>Mirror</c> turned into <c>Clamp</c>; mipmapped resources require <c>normalizedCoords != 0</c>; linear-memory descriptor stored verbatim).</para>
    /// <para>Source: CUDA Runtime API, "Texture Object Management", <c>cudaCreateTextureObject</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateTextureObject")]
    public static unsafe void cudaCreateTextureObject(
        out cudaTextureObject_t pTexObject,
        in cudaResourceDesc pResDesc,
        in cudaTextureDesc pTexDesc,
        void* pResViewDesc = null)
    {
        if (pResViewDesc is not null)
        {
            throw new NotSupportedException("Resource view descriptors are not yet supported.");
        }

        ResolveTextureResource(
            in pResDesc,
            out var channelDesc,
            out var arrayEntry,
            out var mipmappedEntry,
            out var elementSize,
            out var componentCount);
        var storedTexDesc = TextureValidation.ValidateAndNormalizeTextureDesc(
            pResDesc.resType,
            in channelDesc,
            in pTexDesc,
            nameof(pTexDesc));
        var entry = new TextureObjectEntry(
            pResDesc,
            storedTexDesc,
            channelDesc,
            arrayEntry,
            mipmappedEntry,
            elementSize,
            componentCount);
        pTexObject = TextureRegistry.AddTextureObject(entry);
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
    /// <para>Throws <see cref="ObjectDisposedException"/> if the array is <see langword="default"/> or freed, and <see cref="ArgumentException"/> if the resource is not an array created with <see cref="cudaArraySurfaceLoadStore"/>.</para>
    /// <para>Result: exact handle creation referencing the array's memory without copying.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management", <c>cudaCreateSurfaceObject</c>.</para>
    /// </remarks>
    [CudaName("cudaCreateSurfaceObject")]
    public static void cudaCreateSurfaceObject(out cudaSurfaceObject_t pSurfObject, in cudaResourceDesc pResDesc)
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

        pSurfObject = TextureRegistry.AddSurfaceObject(new SurfaceObjectEntry(pResDesc, arrayEntry));
    }

    /// <summary>Destroys a surface object handle created by <see cref="cudaCreateSurfaceObject"/>.</summary>
    /// <remarks>
    /// <para>Destroying <see langword="default"/> does nothing; destroying twice throws <see cref="ObjectDisposedException"/>.</para>
    /// <para>Result: exact handle invalidation without freeing the underlying array.</para>
    /// <para>Source: CUDA Runtime API, "Surface Object Management", <c>cudaDestroySurfaceObject</c>.</para>
    /// </remarks>
    [CudaName("cudaDestroySurfaceObject")]
    public static void cudaDestroySurfaceObject(cudaSurfaceObject_t surfObject) =>
        TextureRegistry.DestroySurfaceObject(surfObject.Handle);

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
        in cudaResourceDesc pResDesc,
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
                if (pResDesc.res.linear.devPtr is null)
                {
                    throw new ArgumentException("Linear resource device pointer cannot be null.", nameof(pResDesc));
                }

                TextureValidation.ValidateChannelDesc(in pResDesc.res.linear.desc, nameof(pResDesc), out elementSize, out componentCount);
                channelDesc = pResDesc.res.linear.desc;
                return;
            case cudaResourceType.cudaResourceTypePitch2D:
                ValidatePitch2DResource(in pResDesc.res.pitch2D, nameof(pResDesc), out elementSize, out componentCount);
                channelDesc = pResDesc.res.pitch2D.desc;
                return;
            default:
                throw new ArgumentException("Invalid resource type.", nameof(pResDesc));
        }
    }

    private static unsafe void ValidatePitch2DResource(
        in cudaResourcePitch2D pitch2D,
        string paramName,
        out nuint elementSize,
        out int componentCount)
    {
        if (pitch2D.devPtr is null)
        {
            throw new ArgumentException("Pitch2D resource device pointer cannot be null.", paramName);
        }

        TextureValidation.ValidateChannelDesc(in pitch2D.desc, paramName, out elementSize, out componentCount);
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
