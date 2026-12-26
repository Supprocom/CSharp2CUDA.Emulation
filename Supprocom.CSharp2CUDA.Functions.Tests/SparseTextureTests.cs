using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SparseTextureTests
{
    [Fact]
    public unsafe void SparsePropertiesMapCopySurfaceAndUnmap()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var array, in desc, 256, 128, cudaArraySparse | cudaArraySurfaceLoadStore);
        var res = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        res.res.array.array = array;
        cudaCreateSurfaceObject(out var surf, in res);
        try
        {
            cudaArrayGetSparseProperties(out var props, array);
            Assert.Equal((uint)128, props.tileExtent.width);
            Assert.Equal((uint)128, props.tileExtent.height);
            Assert.Equal((uint)1, props.tileExtent.depth);
            Assert.Equal(1u, props.miptailFirstLevel);
            Assert.Equal(0ul, props.miptailSize);
            Assert.Equal(cudaArraySparsePropertiesSingleMipTail, props.flags);

            var mapInfo = new CUarrayMapInfo
            {
                resourceType = CUresourcetype.CU_RESOURCE_TYPE_ARRAY,
                subresourceType = CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL,
                memOperationType = CUmemOperationType.CU_MEM_OPERATION_TYPE_MAP,
            };
            mapInfo.resource.array = array;
            mapInfo.subresource.sparseLevel = new CUarrayMapInfoSparseLevel
            {
                extentWidth = 128,
                extentHeight = 128,
                extentDepth = 1,
            };
            cuMemMapArrayAsync(&mapInfo, 1, default);

            var host = Enumerable.Repeat(5f, 256 * 128).ToArray();
            fixed (float* p = host)
            {
                cudaMemcpy2DToArrayAsync(array, 0, 0, p, 256 * 4, 256 * 4, 128, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var entry = TextureRegistry.GetArray(array.Handle);
            Assert.True(entry.IsTexelMapped(10, 10, 0));
            Assert.False(entry.IsTexelMapped(200, 10, 0));
            Assert.Equal(5f, surf2Dread<float>(surf, 10 * 4, 10));
            Assert.Equal(0f, surf2Dread<float>(surf, 200 * 4, 10));
            surf2Dwrite(9f, surf, 200 * 4, 10);
            Assert.Equal(0f, surf2Dread<float>(surf, 200 * 4, 10));
            AssertInvalidMapBatchAndUnmap(array, surf, entry, mapInfo);
        }
        finally { cudaDestroySurfaceObject(surf); cudaFreeArray(array); }
    }

    private static unsafe void AssertInvalidMapBatchAndUnmap(
        cudaArray_t array,
        cudaSurfaceObject_t surf,
        TextureArrayEntry entry,
        CUarrayMapInfo mapInfo)
    {
        var invalid = mapInfo;
        invalid.subresource.sparseLevel.offsetX = 64;
        CUarrayMapInfo[] batch = [mapInfo, invalid];
        fixed (CUarrayMapInfo* pBatch = batch)
        {
            var addr = (nint)pBatch;
            Assert.Throws<ArgumentException>("mapInfoList", () => cuMemMapArrayAsync((CUarrayMapInfo*)addr, 2, default));
        }

        Assert.True(entry.IsTexelMapped(10, 10, 0));
        mapInfo.memOperationType = CUmemOperationType.CU_MEM_OPERATION_TYPE_UNMAP;
        cuMemMapArrayAsync(&mapInfo, 1, default);
        Assert.False(entry.IsTexelMapped(10, 10, 0));
        Assert.Equal(0f, surf2Dread<float>(surf, 10 * 4, 10));
        _ = array;
    }

    [Fact]
    public unsafe void StandardVulkanTileShapesAndMipTail()
    {
        var d1 = cudaCreateChannelDesc<byte>();
        var d2 = cudaCreateChannelDesc<ushort>();
        var d4 = cudaCreateChannelDesc<float>();
        var d8 = cudaCreateChannelDesc<uint2>();
        var d16 = cudaCreateChannelDesc<float4>();

        cudaMalloc3DArray(out var a2d1, in d1, make_cudaExtent(256, 256, 0), cudaArraySparse);
        cudaMalloc3DArray(out var a2d2, in d2, make_cudaExtent(256, 128, 0), cudaArraySparse);
        cudaMalloc3DArray(out var a2d8, in d8, make_cudaExtent(128, 64, 0), cudaArraySparse);
        cudaMalloc3DArray(out var a2d16, in d16, make_cudaExtent(64, 64, 0), cudaArraySparse);
        cudaMalloc3DArray(out var a3d4, in d4, make_cudaExtent(32, 32, 16), cudaArraySparse);
        cudaMallocMipmappedArray(out var mip, in d4, make_cudaExtent(256, 256, 0), 9, cudaArraySparse);
        try
        {
            cudaArrayGetSparseProperties(out var p1, a2d1);
            Assert.Equal(new cudaArraySparseTileExtent { width = 256, height = 256, depth = 1 }, p1.tileExtent);
            cudaArrayGetSparseProperties(out var p2, a2d2);
            Assert.Equal(new cudaArraySparseTileExtent { width = 256, height = 128, depth = 1 }, p2.tileExtent);
            cudaArrayGetSparseProperties(out var p8, a2d8);
            Assert.Equal(new cudaArraySparseTileExtent { width = 128, height = 64, depth = 1 }, p8.tileExtent);
            cudaArrayGetSparseProperties(out var p16, a2d16);
            Assert.Equal(new cudaArraySparseTileExtent { width = 64, height = 64, depth = 1 }, p16.tileExtent);
            cudaArrayGetSparseProperties(out var p3d, a3d4);
            Assert.Equal(new cudaArraySparseTileExtent { width = 32, height = 32, depth = 16 }, p3d.tileExtent);

            cudaMipmappedArrayGetSparseProperties(out var pm, mip);
            Assert.Equal(2u, pm.miptailFirstLevel);
            Assert.Equal(65536ul, pm.miptailSize);
            Assert.Equal(cudaArraySparsePropertiesSingleMipTail, pm.flags);

            cudaGetMipmappedArrayLevel(out var lvl2, mip, 2);
            Assert.Throws<ArgumentException>("array", () => cudaArrayGetSparseProperties(out _, lvl2));

            var tailMap = new CUarrayMapInfo
            {
                resourceType = CUresourcetype.CU_RESOURCE_TYPE_MIPMAPPED_ARRAY,
                subresourceType = CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL,
                memOperationType = CUmemOperationType.CU_MEM_OPERATION_TYPE_MAP,
            };
            tailMap.resource.mipmap = mip;
            cuMemMapArrayAsync(&tailMap, 1, default);
            Assert.True(TextureRegistry.GetArray(lvl2.Handle).IsTexelMapped(0, 0, 0));
        }
        finally
        {
            cudaFreeMipmappedArray(mip);
            cudaFreeArray(a3d4);
            cudaFreeArray(a2d16);
            cudaFreeArray(a2d8);
            cudaFreeArray(a2d2);
            cudaFreeArray(a2d1);
        }
    }

    [Fact]
    public unsafe void HostQueriesPitchAndOverlapCopy()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var arr1d, in desc, 4, 0, cudaArraySurfaceLoadStore);
        try
        {
            AssertHostObjectQueries(arr1d, desc);
            AssertPitchAndOverlapCopy(arr1d);
        }
        finally
        {
            cudaFreeArray(arr1d);
        }
    }

    private static unsafe void AssertHostObjectQueries(cudaArray_t arr1d, cudaChannelFormatDesc desc)
    {
        cudaArrayGetInfo(out var gotDesc, out var gotExtent, out var gotFlags, arr1d);
        Assert.Equal(desc, gotDesc);
        Assert.Equal(make_cudaExtent(4, 0, 0), gotExtent);
        Assert.Equal(cudaArraySurfaceLoadStore, gotFlags);
        cudaGetChannelDesc(out var chDesc, arr1d);
        Assert.Equal(desc, chDesc);
        Assert.Throws<ArgumentException>("array", () => cudaArrayGetSparseProperties(out _, arr1d));

        var res = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        res.res.array.array = arr1d;
        var texDesc = new cudaTextureDesc { maxAnisotropy = 8, sRGB = 1 };
        cudaCreateTextureObject(out var tex, in res, in texDesc);
        cudaCreateSurfaceObject(out var surf, in res);
        try
        {
            texDesc.sRGB = 0;
            cudaGetTextureObjectTextureDesc(out var storedTex, tex);
            Assert.Equal(1, storedTex.sRGB); Assert.Equal(8u, storedTex.maxAnisotropy);
            cudaGetTextureObjectResourceDesc(out var storedRes, tex);
            Assert.Equal(arr1d, storedRes.res.array.array);
            cudaGetSurfaceObjectResourceDesc(out var storedSurfRes, surf);
            Assert.Equal(arr1d, storedSurfRes.res.array.array);
            Assert.Throws<ArgumentException>("texObject", () => cudaGetTextureObjectResourceViewDesc(out _, tex));
        }
        finally { cudaDestroySurfaceObject(surf); cudaDestroyTextureObject(tex); }
    }

    private static unsafe void AssertPitchAndOverlapCopy(cudaArray_t arr1d)
    {
        float[] init = [1f, 2f, 4f, 8f];
        fixed (float* p = init)
        {
            cudaMemcpy2DToArray(arr1d, 0, 0, p, 16, 16, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
        }

        cudaMemcpy2DArrayToArray(arr1d, 0, 0, arr1d, 4, 0, 8, 1);
        var readBack = new float[4];
        fixed (float* p = readBack)
        {
            cudaMemcpy2DFromArrayAsync(p, 16, arr1d, 0, 0, 16, 1, cudaMemcpyKind.cudaMemcpyDeviceToHost);
        }

        float[] expected = [2f, 4f, 4f, 8f];
        Assert.Equal(expected, readBack);

        var out3D = new float[4];
        fixed (float* p = out3D)
        {
            var parms = new cudaMemcpy3DParms
            {
                srcArray = arr1d,
                dstPtr = make_cudaPitchedPtr(p, 16, 4, 1),
                extent = make_cudaExtent(4, 1, 1),
                kind = cudaMemcpyKind.cudaMemcpyDeviceToHost,
            };
            Assert.Equal(0, cudaMemcpy3DAsync(in parms));
        }

        Assert.Equal(expected, out3D);

        cudaMallocPitch(out var devPtr, out var pitch, 100, 2);
        Assert.Equal((nuint)128, pitch);
        Assert.True(devPtr is not null);
        Assert.Equal(0, cudaFree(devPtr));
        Assert.Equal(1, cudaFree(devPtr));
        Assert.Equal(0, cudaFree(null));
        cudaMallocPitch(out var zeroPtr, out var zeroPitch, 0, 2);
        Assert.True(zeroPtr is null);
        Assert.Equal((nuint)0, zeroPitch);
    }
}
