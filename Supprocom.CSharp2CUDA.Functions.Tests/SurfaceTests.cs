using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SurfaceTests
{
    [Fact]
    public void Row01And02Surf1DReadUsesByteOffset()
    {
        var (array, surf) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        try
        {
            Assert.Equal(2f, surf1Dread<float>(surf, 4));
            Assert.Equal(4f, surf1Dread<float>(surf, 8));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row03OutOfRangeTrapThrowsArgumentOutOfRangeExceptionDirectAndInLaunch()
    {
        var (array, surf) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        try
        {
            Assert.Throws<ArgumentOutOfRangeException>("x", () => surf1Dread<float>(surf, 16));
            Assert.Throws<ArgumentOutOfRangeException>("x", () => launch(new dim3(1), new dim3(1), () => _ = surf1Dread<float>(surf, 16)));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row04And05ZeroAndClampReads()
    {
        var (array, surf) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        try
        {
            Assert.Equal(0f, surf1Dread<float>(surf, 16, cudaSurfaceBoundaryMode.cudaBoundaryModeZero));
            Assert.Equal(8f, surf1Dread<float>(surf, 16, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
            Assert.Equal(0f, surf1Dread<float>(surf, -4, cudaSurfaceBoundaryMode.cudaBoundaryModeZero));
            Assert.Equal(1f, surf1Dread<float>(surf, -4, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void AReadWithoutABoundaryModeTraps()
    {
        var (array, surf) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        try
        {
            Assert.Equal(2f, surf1Dread<float>(surf, 4));
            Assert.Equal(2f, surf1Dread<float>(surf, 4, cudaSurfaceBoundaryMode.cudaBoundaryModeZero));
            surf1Dread(out float without, surf, 4);
            surf1Dread(out float clamped, surf, 4, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp);
            Assert.Equal(2f, without);
            Assert.Equal(2f, clamped);
            Assert.Throws<ArgumentOutOfRangeException>("x", () => surf1Dread<float>(surf, 16));
            Assert.Throws<ArgumentOutOfRangeException>("x", () => surf1Dread(out float _, surf, 16));
            Assert.Equal(8f, surf1Dread<float>(surf, 16, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row06And07WriteZeroDropsAndClampWritesLastElement()
    {
        var (array, surf) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        try
        {
            surf1Dwrite(5f, surf, 16, cudaSurfaceBoundaryMode.cudaBoundaryModeZero);
            float[] expectedZero = [1f, 2f, 4f, 8f];
            Assert.Equal(expectedZero, ReadFloat1D(surf, 4));
            surf1Dwrite(5f, surf, 16, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp);
            float[] expectedClamp = [1f, 2f, 4f, 5f];
            Assert.Equal(expectedClamp, ReadFloat1D(surf, 4));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row08UnalignedXThrowsInEveryMode()
    {
        var (array, surf) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        try
        {
            Assert.Throws<ArgumentException>("x", () => surf1Dread<float>(surf, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeTrap));
            Assert.Throws<ArgumentException>("x", () => surf1Dread<float>(surf, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeZero));
            Assert.Throws<ArgumentException>("x", () => surf1Dread<float>(surf, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row09ClampOnWidthNotMultipleOfElementSizeAndTooNarrowWidth()
    {
        var desc = cudaCreateChannelDesc<byte>();
        cudaMallocArray(out var array6, in desc, 6, 0, cudaArraySurfaceLoadStore);
        cudaMallocArray(out var array3, in desc, 3, 0, cudaArraySurfaceLoadStore);
        var surf6 = CreateSurface(array6);
        var surf3 = CreateSurface(array3);
        try
        {
            byte[] bytes = [0, 1, 2, 3, 4, 5];
            fixed (byte* p = bytes)
            {
                cudaMemcpy2DToArray(array6, 0, 0, p, 6, 6, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
                cudaMemcpy2DToArray(array3, 0, 0, p, 3, 3, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            Assert.Equal(0x03020100u, surf1Dread<uint>(surf6, 8, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
            Assert.Equal(0u, surf1Dread<uint>(surf3, 0, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
        }
        finally
        {
            cudaDestroySurfaceObject(surf3);
            cudaDestroySurfaceObject(surf6);
            cudaFreeArray(array3);
            cudaFreeArray(array6);
        }
    }

    [Fact]
    public unsafe void Row10To13Surf2DReinterpretAndBoundaryModes()
    {
        var desc = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(out var array, in desc, 4, 2, cudaArraySurfaceLoadStore);
        var surf = CreateSurface(array);
        try
        {
            var data = Enumerable.Range(0, 32).Select(static i => (byte)i).ToArray();
            fixed (byte* p = data)
            {
                cudaMemcpy2DToArray(array, 0, 0, p, 16, 16, 2, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var v = surf2Dread<uchar4>(surf, 4, 1);
            Assert.Equal((byte)20, v.x);
            Assert.Equal((byte)21, v.y);
            Assert.Equal((byte)22, v.z);
            Assert.Equal((byte)23, v.w);
            Assert.Equal((byte)5, surf2Dread<byte>(surf, 5, 0));
            Assert.Equal(0x13121110u, surf2Dread<uint>(surf, 0, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp));
            Assert.Equal(0u, surf2Dread<uint>(surf, 0, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeZero));
            Assert.Throws<ArgumentOutOfRangeException>("y", () => surf2Dread<uint>(surf, 0, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeTrap));
            surf2Dread(out uchar4 outVal, surf, 4, 1);
            Assert.Equal(v, outVal);
            surf2Dwrite((byte)99, surf, 5, 0);
            Assert.Equal((byte)99, surf2Dread<byte>(surf, 5, 0));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row14CubemapLayeredUsesSixTimesCubePlusFace()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(out var array, in desc, make_cudaExtent(1, 1, 12), cudaArrayCubemap | cudaArrayLayered | cudaArraySurfaceLoadStore);
        var surf = CreateSurface(array);
        try
        {
            for (var lf = 0; lf < 12; lf++)
            {
                surfCubemapLayeredwrite(100f + lf, surf, 0, 0, lf);
            }

            Assert.Equal(109f, surfCubemapLayeredread<float>(surf, 0, 0, 9));
            surfCubemapLayeredread(out float outVal, surf, 0, 0, 9);
            Assert.Equal(109f, outVal);
            Assert.Throws<ArgumentOutOfRangeException>("layerFace", () => surfCubemapLayeredread<float>(surf, 0, 0, 12));
        }
        finally
        {
            cudaDestroySurfaceObject(surf);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row15And16OutOverloadAndSharedBackingMemory()
    {
        var (array, surf1) = CreateFloat1DSurface([1f, 2f, 4f, 8f]);
        var surf2 = CreateSurface(array);
        try
        {
            surf1Dread(out float d, surf1, 12);
            Assert.Equal(8f, d);
            surf1Dwrite(42f, surf1, 8);
            Assert.Equal(42f, surf1Dread<float>(surf2, 8));
            float readBack = 0f;
            cudaMemcpy2DFromArray(&readBack, 4, array, 8, 0, 4, 1, cudaMemcpyKind.cudaMemcpyDeviceToHost);
            Assert.Equal(42f, readBack);
        }
        finally
        {
            cudaDestroySurfaceObject(surf2);
            cudaDestroySurfaceObject(surf1);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Shape3DLayeredAndCubemapSurfacesWorkAndRejectMismatches()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(out var arr3D, in desc, make_cudaExtent(2, 2, 2), cudaArraySurfaceLoadStore);
        cudaMalloc3DArray(out var arr1DL, in desc, make_cudaExtent(2, 0, 3), cudaArrayLayered | cudaArraySurfaceLoadStore);
        cudaMalloc3DArray(out var arr2DL, in desc, make_cudaExtent(2, 2, 3), cudaArrayLayered | cudaArraySurfaceLoadStore);
        cudaMalloc3DArray(out var arrCube, in desc, make_cudaExtent(2, 2, 6), cudaArrayCubemap | cudaArraySurfaceLoadStore);
        var s3D = CreateSurface(arr3D);
        var s1DL = CreateSurface(arr1DL);
        var s2DL = CreateSurface(arr2DL);
        var sCube = CreateSurface(arrCube);
        try
        {
            surf3Dwrite(7f, s3D, 4, 1, 1);
            surf3Dread(out float v3, s3D, 4, 1, 1);
            Assert.Equal(7f, v3);
            Assert.Equal(7f, surf3Dread<float>(s3D, 4, 1, 1));
            Assert.Throws<ArgumentOutOfRangeException>("z", () => surf3Dread<float>(s3D, 0, 0, 2));

            surf1DLayeredwrite(11f, s1DL, 4, 2);
            surf1DLayeredread(out float v1l, s1DL, 4, 2);
            Assert.Equal(11f, v1l);
            Assert.Equal(11f, surf1DLayeredread<float>(s1DL, 4, 2));
            Assert.Throws<ArgumentOutOfRangeException>("layer", () => surf1DLayeredread<float>(s1DL, 0, 3));

            surf2DLayeredwrite(13f, s2DL, 4, 1, 2);
            surf2DLayeredread(out float v2l, s2DL, 4, 1, 2);
            Assert.Equal(13f, v2l);
            Assert.Equal(13f, surf2DLayeredread<float>(s2DL, 4, 1, 2));
            Assert.Throws<ArgumentOutOfRangeException>("layer", () => surf2DLayeredread<float>(s2DL, 0, 0, 3));

            surfCubemapwrite(17f, sCube, 4, 1, 5);
            surfCubemapread(out float vc, sCube, 4, 1, 5);
            Assert.Equal(17f, vc);
            Assert.Equal(17f, surfCubemapread<float>(sCube, 4, 1, 5));
            Assert.Throws<ArgumentOutOfRangeException>("face", () => surfCubemapread<float>(sCube, 0, 0, 6));

            AssertSurfaceMismatches(s3D, s1DL);
        }
        finally
        {
            cudaDestroySurfaceObject(sCube);
            cudaDestroySurfaceObject(s2DL);
            cudaDestroySurfaceObject(s1DL);
            cudaDestroySurfaceObject(s3D);
            cudaFreeArray(arrCube);
            cudaFreeArray(arr2DL);
            cudaFreeArray(arr1DL);
            cudaFreeArray(arr3D);
        }
    }

    private static void AssertSurfaceMismatches(cudaSurfaceObject_t s3D, cudaSurfaceObject_t s1DL)
    {
        Assert.Throws<ArgumentException>("surfObj", () => surf1Dread<float>(s3D, 0));
        Assert.Throws<ArgumentException>("surfObj", () => surf2Dread<float>(s1DL, 0, 0));
        Assert.Throws<ArgumentException>("surfObj", () => surf1Dread<double>(s3D, 0));
    }

    private static unsafe (cudaArray_t Array, cudaSurfaceObject_t Surface) CreateFloat1DSurface(float[] values)
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var array, in desc, (nuint)values.Length, 0, cudaArraySurfaceLoadStore);
        fixed (float* p = values)
        {
            cudaMemcpy2DToArray(array, 0, 0, p, (nuint)(values.Length * 4), (nuint)(values.Length * 4), 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
        }

        return (array, CreateSurface(array));
    }

    private static cudaSurfaceObject_t CreateSurface(cudaArray_t array)
    {
        var res = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        res.res.array.array = array;
        cudaCreateSurfaceObject(out var surf, in res);
        return surf;
    }

    private static float[] ReadFloat1D(cudaSurfaceObject_t surf, int count)
    {
        var result = new float[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = surf1Dread<float>(surf, i * 4);
        }

        return result;
    }
}
