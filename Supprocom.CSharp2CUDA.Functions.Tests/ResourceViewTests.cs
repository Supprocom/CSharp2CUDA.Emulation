using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

// What a texture object reads through a cudaResourceViewDesc.
public sealed unsafe class ResourceViewTests
{
    private static readonly cudaTextureDesc Point = new();

    private static readonly cudaTextureDesc PointMipmapped = new() { normalizedCoords = 1, maxMipmapLevelClamp = 99.0f };

    [Fact]
    public void AFormatReadsTheSameBitsAsAnotherType()
    {
        var array = MakeArray<uint>([0x3FC00000u, 0xC0200000u], 2, 1);
        var view = new cudaResourceViewDesc { format = cudaResourceViewFormat.cudaResViewFormatFloat1, width = 2, height = 1 };
        WithTexture(Resource(array), Point, view, texture =>
        {
            Assert.Equal(1.5f, tex2D<float>(texture, 0.5f, 0.5f));
            Assert.Equal(-2.5f, tex2D<float>(texture, 1.5f, 0.5f));
            Assert.Throws<ArgumentException>("texObj", () => tex2D<uint>(texture, 0.5f, 0.5f));
        });
        cudaFreeArray(array);
    }

    [Fact]
    public void ABlockCompressedFormatReadsFourTexelsPerElement()
    {
        // Two BC1 blocks side by side: red, blue and the two colours between them; then the same with red and blue swapped.
        var array = MakeArray<uint2>([make_uint2(0x001FF800u, 0xE4E4E4E4u), make_uint2(0xF800001Fu, 0xE4E4E4E4u)], 2, 1);
        var view = new cudaResourceViewDesc { format = cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed1, width = 8, height = 4 };
        WithTexture(Resource(array), Point, view, texture =>
        {
            Assert.Equal(make_float4(1.0f, 0.0f, 0.0f, 1.0f), tex2D<float4>(texture, 0.5f, 0.5f));
            Assert.Equal(make_float4(0.0f, 0.0f, 1.0f, 1.0f), tex2D<float4>(texture, 1.5f, 3.5f));
            Assert.Equal(make_float4(0.0f, 0.0f, 1.0f, 1.0f), tex2D<float4>(texture, 4.5f, 0.5f));
            Assert.Equal(make_float4(1.0f, 0.0f, 0.0f, 1.0f), tex2D<float4>(texture, 5.5f, 0.5f));
        });
        AssertRefused(Resource(array), Point, view with { width = 2, height = 1 });
        cudaFreeArray(array);
    }

    [Fact]
    public void LayersCountFromTheFirstLayerOfTheView()
    {
        var array = MakeLayers([10.0f, 20.0f, 30.0f], cudaArrayLayered);
        var view = new cudaResourceViewDesc { width = 1, height = 1, depth = 3, firstLayer = 1, lastLayer = 2 };
        WithTexture(Resource(array), Point, view, texture =>
        {
            Assert.Equal(20.0f, tex2DLayered<float>(texture, 0.5f, 0.5f, 0));
            Assert.Equal(30.0f, tex2DLayered<float>(texture, 0.5f, 0.5f, 1));
            Assert.Equal(30.0f, tex2DLayered<float>(texture, 0.5f, 0.5f, 2));
        });
        AssertRefused(Resource(array), Point, view with { lastLayer = 3 });
        AssertRefused(Resource(array), Point, view with { firstLayer = 2, lastLayer = 1 });
        cudaFreeArray(array);
    }

    [Fact]
    public void ACubemapKeepsItsSixFacesAndALayeredOneItsWholeCubes()
    {
        var cube = MakeLayers([1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f], cudaArrayCubemap);
        var view = new cudaResourceViewDesc { width = 1, height = 1, depth = 6 };
        WithTexture(Resource(cube), Point, view, texture => Assert.Equal(6.0f, texCubemap<float>(texture, 0.0f, 0.0f, -1.0f)));
        AssertRefused(Resource(cube), Point, view with { lastLayer = 5 });
        cudaFreeArray(cube);

        var cubes = MakeLayers([.. Enumerable.Range(1, 12).Select(i => (float)i)], cudaArrayCubemap | cudaArrayLayered);
        var second = new cudaResourceViewDesc { width = 1, height = 1, depth = 12, firstLayer = 6, lastLayer = 11 };
        WithTexture(Resource(cubes), Point, second, texture => Assert.Equal(7.0f, texCubemapLayered<float>(texture, 1.0f, 0.0f, 0.0f, 0)));
        AssertRefused(Resource(cubes), Point, second with { firstLayer = 5 });
        cudaFreeArray(cubes);
    }

    [Theory]
    [InlineData(1u, 2u, 0.0f, 0.0f, 3.0f)]
    [InlineData(1u, 2u, 0.0f, 5.0f, 9.0f)]
    [InlineData(1u, 2u, 1.0f, 0.0f, 9.0f)] // the clamps count from the view's level zero too
    [InlineData(1u, 1u, 0.0f, 5.0f, 3.0f)]
    [InlineData(0u, 2u, 0.0f, 0.0f, 1.0f)]
    public void LevelsCountFromTheFirstLevelOfTheView(uint first, uint last, float minimumClamp, float level, float expected)
    {
        var mipmap = MakeMipmap([1.0f, 3.0f, 9.0f]);
        var view = new cudaResourceViewDesc { width = 4, firstMipmapLevel = first, lastMipmapLevel = last };
        WithTexture(Resource(mipmap), PointMipmapped with { minMipmapLevelClamp = minimumClamp }, view, texture =>
            Assert.Equal(expected, tex1DLod<float>(texture, 0.5f, level)));
        cudaFreeMipmappedArray(mipmap);
    }

    [Fact]
    public void TheExtentIsTheOneOfTheWholeResource()
    {
        var mipmap = MakeMipmap([1.0f, 3.0f, 9.0f]);
        var view = new cudaResourceViewDesc { width = 2, firstMipmapLevel = 1, lastMipmapLevel = 2 };
        AssertRefused(Resource(mipmap), PointMipmapped, view); // 2 is the width of level 1
        AssertRefused(Resource(mipmap), PointMipmapped, view with { width = 4, lastMipmapLevel = 3 });
        cudaFreeMipmappedArray(mipmap);
    }

    [Fact]
    public void ASparseArrayIsAskedForItsOwnLayer()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(out var array, in desc, make_cudaExtent(128, 128, 3), cudaArraySparse | cudaArrayLayered);
        var map = new CUarrayMapInfo
        {
            resourceType = CUresourcetype.CU_RESOURCE_TYPE_ARRAY,
            subresourceType = CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL,
            memOperationType = CUmemOperationType.CU_MEM_OPERATION_TYPE_MAP,
        };
        map.resource.array = array;
        map.subresource.sparseLevel = new CUarrayMapInfoSparseLevel { layer = 1, extentWidth = 128, extentHeight = 128, extentDepth = 1 };
        cuMemMapArrayAsync(&map, 1, default);

        var view = new cudaResourceViewDesc { width = 128, height = 128, depth = 3, firstLayer = 1, lastLayer = 2 };
        WithTexture(Resource(array), Point, view, texture =>
        {
            _ = tex2DLayered<float>(texture, 0.5f, 0.5f, 0, out var firstIsResident);
            _ = tex2DLayered<float>(texture, 0.5f, 0.5f, 1, out var secondIsResident);
            Assert.True(firstIsResident);
            Assert.False(secondIsResident);
        });
        cudaFreeArray(array);
    }

    private static cudaResourceDesc Resource(cudaArray_t array)
    {
        var resource = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        resource.res.array.array = array;
        return resource;
    }

    private static cudaResourceDesc Resource(cudaMipmappedArray_t mipmap)
    {
        var resource = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
        resource.res.mipmap.mipmap = mipmap;
        return resource;
    }

    private static void WithTexture(
        cudaResourceDesc resource, cudaTextureDesc textureDesc, cudaResourceViewDesc view, Action<cudaTextureObject_t> read)
    {
        cudaCreateTextureObject(out var texture, in resource, in textureDesc, &view);
        try
        {
            read(texture);
        }
        finally
        {
            cudaDestroyTextureObject(texture);
        }
    }

    private static void AssertRefused(cudaResourceDesc resource, cudaTextureDesc textureDesc, cudaResourceViewDesc view) =>
        Assert.Throws<ArgumentException>("pResViewDesc", () => WithTexture(resource, textureDesc, view, _ => { }));

    private static cudaArray_t MakeArray<T>(T[] elements, int width, int height)
        where T : unmanaged
    {
        var desc = cudaCreateChannelDesc<T>();
        cudaMallocArray(out var array, in desc, (nuint)width, (nuint)height);
        Fill(array, elements, height);
        return array;
    }

    // One texel per layer or face.
    private static cudaArray_t MakeLayers(float[] values, uint flags)
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(out var array, in desc, make_cudaExtent(1, 1, (nuint)values.Length), flags);
        fixed (float* source = values)
        {
            var copy = new cudaMemcpy3DParms
            {
                srcPtr = make_cudaPitchedPtr(source, sizeof(float), 1, 1),
                dstArray = array,
                extent = make_cudaExtent(1, 1, (nuint)values.Length),
                kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
            };
            cudaMemcpy3D(in copy);
        }

        return array;
    }

    // One row of 4, 2 and 1 texels, each level of one value.
    private static cudaMipmappedArray_t MakeMipmap(float[] values)
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMallocMipmappedArray(out var mipmap, in desc, make_cudaExtent(4, 0, 0), (uint)values.Length);
        for (var level = 0; level < values.Length; level++)
        {
            cudaGetMipmappedArrayLevel(out var array, mipmap, (uint)level);
            Fill(array, Enumerable.Repeat(values[level], 4 >> level).ToArray(), 1);
        }

        return mipmap;
    }

    private static void Fill<T>(cudaArray_t array, T[] elements, int height)
        where T : unmanaged
    {
        var rowBytes = (nuint)(elements.Length / height * sizeof(T));
        fixed (T* source = elements)
        {
            cudaMemcpy2DToArray(array, 0, 0, source, rowBytes, rowBytes, (nuint)height, cudaMemcpyKind.cudaMemcpyHostToDevice);
        }
    }
}
