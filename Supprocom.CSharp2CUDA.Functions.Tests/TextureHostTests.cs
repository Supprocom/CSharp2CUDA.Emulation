using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class TextureHostTests
{
    [Fact]
    public void Row01CreateChannelDescFloat4()
    {
        var desc = cudaCreateChannelDesc<float4>();
        Assert.Equal(new cudaChannelFormatDesc { x = 32, y = 32, z = 32, w = 32, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, desc);
    }

    [Fact]
    public void Row02CreateChannelDescShort2()
    {
        var desc = cudaCreateChannelDesc<short2>();
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 16, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindSigned }, desc);
    }

    [Fact]
    public void Row03CreateChannelDescUchar4()
    {
        var desc = cudaCreateChannelDesc<uchar4>();
        Assert.Equal(new cudaChannelFormatDesc { x = 8, y = 8, z = 8, w = 8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsigned }, desc);
    }

    [Fact]
    public void Row04CreateChannelDescHalf2()
    {
        var desc = cudaCreateChannelDescHalf2();
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 16, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, desc);
    }

    [Fact]
    public void Row05MallocArrayAcceptsUnsignedNormalized8X4()
    {
        var desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X4);
        cudaMallocArray(out var array, in desc, 4, 2);
        try
        {
            Assert.NotEqual(default, array);
        }
        finally
        {
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row06TextureObjectAllowsLinearFilterOnUnsignedNormalized8X1InElementTypeMode()
    {
        var desc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X1);
        cudaMallocArray(out var array, in desc, 4, 2);
        cudaTextureObject_t tex = default;
        try
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            var texDesc = new cudaTextureDesc
            {
                filterMode = cudaTextureFilterMode.cudaFilterModeLinear,
                readMode = cudaTextureReadMode.cudaReadModeElementType,
            };
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.NotEqual(default, tex);
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row07MallocArrayRejectsThreeComponentUnsignedDesc()
    {
        var desc = cudaCreateChannelDesc(8, 8, 8, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned);
        Assert.Throws<ArgumentException>("desc", () => cudaMallocArray(out _, in desc, 4, 2));
    }

    [Fact]
    public unsafe void Row08Memcpy2DFromArrayUsesByteOffsetAndWidth()
    {
        var array = CreateUchar4Array4x2WithRamp();
        try
        {
            var dst = new byte[4];
            fixed (byte* dstPtr = dst)
            {
                cudaMemcpy2DFromArray(dstPtr, 4, array, 4, 1, 4, 1, cudaMemcpyKind.cudaMemcpyDeviceToHost);
            }

            byte[] expected = [20, 21, 22, 23];
            Assert.Equal(expected, dst);
        }
        finally
        {
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row09Memcpy2DToArrayOutOfRowBoundsThrowsAndLeavesDestinationUnchanged()
    {
        var array = CreateUchar4Array4x2WithRamp();
        try
        {
            byte[] patch = [99, 98, 97, 96];
            fixed (byte* patchPtr = patch)
            {
                var address = (nint)patchPtr;
                Assert.Throws<ArgumentException>(
                    "width",
                    () => cudaMemcpy2DToArray(array, 14, 0, (void*)address, 4, 4, 1, cudaMemcpyKind.cudaMemcpyHostToDevice));
            }

            var readBack = ReadAllBytes(array, 16, 2);
            Assert.Equal(Enumerable.Range(0, 32).Select(static i => (byte)i).ToArray(), readBack);
        }
        finally
        {
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row10Memcpy3DUsesElementOffsetForArray()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(out var array, in desc, make_cudaExtent(2, 2, 2));
        try
        {
            float[] source = [0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f];
            fixed (float* srcPtr = source)
            {
                var upload = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(srcPtr, 2 * sizeof(float), 2, 2),
                    dstArray = array,
                    extent = make_cudaExtent(2, 2, 2),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in upload);
            }

            var value = -1f;
            var download = new cudaMemcpy3DParms
            {
                srcArray = array,
                srcPos = make_cudaPos(1, 1, 1),
                dstPtr = make_cudaPitchedPtr(&value, sizeof(float), 1, 1),
                extent = make_cudaExtent(1, 1, 1),
                kind = cudaMemcpyKind.cudaMemcpyDeviceToHost,
            };
            cudaMemcpy3D(in download);
            Assert.Equal(7f, value);
        }
        finally
        {
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row11MipmappedArrayClampsNumLevelsAndLevelSizes()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMallocMipmappedArray(out var mipmap, in desc, make_cudaExtent(5, 3, 0), 10);
        try
        {
            Assert.Throws<ArgumentException>("level", () => cudaGetMipmappedArrayLevel(out _, mipmap, 3));
            cudaGetMipmappedArrayLevel(out var level2, mipmap, 2);

            float[] single = [42f];
            fixed (float* singlePtr = single)
            {
                cudaMemcpy2DToArray(level2, 0, 0, singlePtr, sizeof(float), sizeof(float), 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var readOne = new float[1];
            fixed (float* dstPtr = readOne)
            {
                cudaMemcpy2DFromArray(dstPtr, sizeof(float), level2, 0, 0, sizeof(float), 1, cudaMemcpyKind.cudaMemcpyDeviceToHost);
            }

            Assert.Equal(42f, readOne[0]);

            var two = new float[2];
            fixed (float* dstPtr = two)
            {
                var address = (nint)dstPtr;
                Assert.Throws<ArgumentException>(
                    "width",
                    () => cudaMemcpy2DFromArray((void*)address, 2 * sizeof(float), level2, 0, 0, 2 * sizeof(float), 1, cudaMemcpyKind.cudaMemcpyDeviceToHost));
            }
        }
        finally
        {
            cudaFreeMipmappedArray(mipmap);
        }
    }

    [Fact]
    public unsafe void Row12TextureObjectRejectsLinearFilterOnUchar4ElementType()
    {
        var array = CreateUchar4Array4x2WithRamp();
        try
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            var texDesc = new cudaTextureDesc
            {
                filterMode = cudaTextureFilterMode.cudaFilterModeLinear,
                readMode = cudaTextureReadMode.cudaReadModeElementType,
            };
            Assert.Throws<ArgumentException>("pTexDesc", () => cudaCreateTextureObject(out _, in resDesc, in texDesc));
        }
        finally
        {
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void Row13TextureObjectAllowsLinearFilterOnUchar4NormalizedFloat()
    {
        var array = CreateUchar4Array4x2WithRamp();
        cudaTextureObject_t tex = default;
        try
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            var texDesc = new cudaTextureDesc
            {
                filterMode = cudaTextureFilterMode.cudaFilterModeLinear,
                readMode = cudaTextureReadMode.cudaReadModeNormalizedFloat,
            };
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.NotEqual(default, tex);
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row14SurfaceObjectRejectsArrayWithoutSurfaceLoadStoreFlag()
    {
        var array = CreateUchar4Array4x2WithRamp();
        try
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            Assert.Throws<ArgumentException>("pResDesc", () => cudaCreateSurfaceObject(out _, in resDesc));
        }
        finally
        {
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void Row15FreeArrayTwiceThrowsObjectDisposedException()
    {
        var array = CreateUchar4Array4x2WithRamp();
        cudaFreeArray(array);
        Assert.Throws<ObjectDisposedException>(() => cudaFreeArray(array));
    }

    [Fact]
    public unsafe void Row16TextureObjectHandleIsEightByteValueType()
    {
        Assert.Equal(8, sizeof(cudaTextureObject_t));
        Assert.Equal(8, sizeof(cudaSurfaceObject_t));
        Assert.True(typeof(cudaTextureObject_t).IsValueType);
    }

    [Fact]
    public void CreateChannelDescCoversHalfAndRemainingVectors()
    {
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 0, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, cudaCreateChannelDescHalf());
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 0, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, cudaCreateChannelDescHalf1());
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 16, z = 16, w = 16, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, cudaCreateChannelDescHalf4());
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 0, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, cudaCreateChannelDesc<Half>());
        Assert.Equal(new cudaChannelFormatDesc { x = 16, y = 16, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindFloat }, cudaCreateChannelDesc<Half2>());
        Assert.Equal(new cudaChannelFormatDesc { x = 8, y = 0, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindSigned }, cudaCreateChannelDesc<sbyte>());
        Assert.Equal(new cudaChannelFormatDesc { x = 32, y = 32, z = 0, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindUnsigned }, cudaCreateChannelDesc<uint2>());
        Assert.Throws<NotSupportedException>(static () => cudaCreateChannelDesc<double>());
    }

    [Fact]
    public unsafe void TextureObjectCopiesDescriptorsAndNormalizesFields()
    {
        var desc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var array, in desc, 4, 2);
        cudaTextureObject_t tex = default;
        try
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            var texDesc = new cudaTextureDesc
            {
                normalizedCoords = 0,
                maxAnisotropy = 99,
            };
            texDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeWrap;
            texDesc.addressMode[1] = cudaTextureAddressMode.cudaAddressModeMirror;
            texDesc.addressMode[2] = cudaTextureAddressMode.cudaAddressModeBorder;
            texDesc.borderColor[0] = 1.5f;

            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            texDesc.addressMode[2] = cudaTextureAddressMode.cudaAddressModeClamp;
            texDesc.borderColor[0] = 9f;

            var entry = TextureRegistry.GetTextureObject(tex.Handle);
            Assert.Equal(cudaTextureAddressMode.cudaAddressModeClamp, entry.TextureDesc.addressMode[0]);
            Assert.Equal(cudaTextureAddressMode.cudaAddressModeClamp, entry.TextureDesc.addressMode[1]);
            Assert.Equal(cudaTextureAddressMode.cudaAddressModeBorder, entry.TextureDesc.addressMode[2]);
            Assert.Equal(1.5f, entry.TextureDesc.borderColor[0]);
            Assert.Equal(16U, entry.TextureDesc.maxAnisotropy);

            var emptyView = default(cudaResourceViewDesc);
            var viewAddress = (nint)(&emptyView);
            Assert.Throws<ArgumentException>("pResViewDesc", () => cudaCreateTextureObject(out _, in resDesc, in texDesc, (void*)viewAddress));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public unsafe void MipmappedAndSurfaceLifecycleAndShapeRules()
    {
        var desc = cudaCreateChannelDesc<float>();
        Assert.Throws<ArgumentException>("extent", () => cudaMalloc3DArray(out _, in desc, make_cudaExtent(4, 2, 5), cudaArrayCubemap));
        Assert.Throws<ArgumentException>("extent", () => cudaMalloc3DArray(out _, in desc, make_cudaExtent(4, 4, 7), cudaArrayCubemap | cudaArrayLayered));
        Assert.Throws<ArgumentException>("extent", () => cudaMalloc3DArray(out _, in desc, make_cudaExtent(4, 0, 0), cudaArrayLayered));
        var noneDesc = cudaCreateChannelDesc(0, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindNone);
        var badDesc = cudaCreateChannelDesc(8, 8, 8, 0, (cudaChannelFormatKind)46);
        Assert.Throws<ArgumentException>("desc", () => cudaMallocArray(out _, in noneDesc, 4));
        Assert.Throws<ArgumentException>("desc", () => cudaMallocArray(out _, in badDesc, 4));

        cudaFreeArray(default);
        cudaFreeMipmappedArray(default);
        cudaDestroyTextureObject(default);
        cudaDestroySurfaceObject(default);

        cudaMallocArray(out var surfArray, in desc, 4, 2, cudaArraySurfaceLoadStore);
        var surfRes = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        surfRes.res.array.array = surfArray;
        cudaCreateSurfaceObject(out var surf, in surfRes);
        cudaDestroySurfaceObject(surf);
        Assert.Throws<ObjectDisposedException>(() => cudaDestroySurfaceObject(surf));
        cudaFreeArray(surfArray);

        cudaMallocMipmappedArray(out var mipmap, in desc, make_cudaExtent(4, 4, 0), 2);
        var mipRes = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
        mipRes.res.mipmap.mipmap = mipmap;
        var badTexDesc = new cudaTextureDesc { normalizedCoords = 0 };
        Assert.Throws<ArgumentException>("pTexDesc", () => cudaCreateTextureObject(out _, in mipRes, in badTexDesc));
        cudaGetMipmappedArrayLevel(out var level0, mipmap, 0);
        cudaFreeMipmappedArray(mipmap);
        Assert.Throws<ObjectDisposedException>(() => cudaGetMipmappedArrayLevel(out _, mipmap, 0));
        Assert.Throws<ObjectDisposedException>(() => TextureRegistry.GetArray(level0.Handle));
    }

    [Fact]
    public unsafe void LinearAndPitch2DResourcePathsCompileAndLinearStoresDescriptorVerbatim()
    {
        var buffer = new uint[8];
        var desc = cudaCreateChannelDesc<uint>();
        fixed (uint* ptr = buffer)
        {
            var linearRes = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeLinear };
            linearRes.res.linear.devPtr = ptr;
            linearRes.res.linear.desc = desc;
            linearRes.res.linear.sizeInBytes = (nuint)(buffer.Length * sizeof(uint));

            var linearTexDesc = new cudaTextureDesc
            {
                filterMode = cudaTextureFilterMode.cudaFilterModeLinear,
                readMode = cudaTextureReadMode.cudaReadModeElementType,
                normalizedCoords = 0,
            };
            linearTexDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeWrap;
            cudaCreateTextureObject(out var linearTex, in linearRes, in linearTexDesc);
            var linearEntry = TextureRegistry.GetTextureObject(linearTex.Handle);
            Assert.Equal(cudaTextureAddressMode.cudaAddressModeWrap, linearEntry.TextureDesc.addressMode[0]);
            cudaDestroyTextureObject(linearTex);

            var pitchRes = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypePitch2D };
            pitchRes.res.pitch2D.devPtr = ptr;
            pitchRes.res.pitch2D.desc = desc;
            pitchRes.res.pitch2D.width = 4;
            pitchRes.res.pitch2D.height = 2;
            pitchRes.res.pitch2D.pitchInBytes = 16;

            var pitchTexDesc = new cudaTextureDesc
            {
                filterMode = cudaTextureFilterMode.cudaFilterModePoint,
                readMode = cudaTextureReadMode.cudaReadModeElementType,
            };
            cudaCreateTextureObject(out var pitchTex, in pitchRes, in pitchTexDesc);
            Assert.NotEqual(default, pitchTex);
            cudaDestroyTextureObject(pitchTex);
        }
    }

    private static unsafe cudaArray_t CreateUchar4Array4x2WithRamp()
    {
        var uc4 = cudaCreateChannelDesc<uchar4>();
        cudaMallocArray(out var array, in uc4, 4, 2);
        var bytes = Enumerable.Range(0, 32).Select(static i => (byte)i).ToArray();
        fixed (byte* srcPtr = bytes)
        {
            cudaMemcpy2DToArray(array, 0, 0, srcPtr, 16, 16, 2, cudaMemcpyKind.cudaMemcpyHostToDevice);
        }

        return array;
    }

    private static unsafe byte[] ReadAllBytes(cudaArray_t array, nuint rowBytes, nuint height)
    {
        var buffer = new byte[(int)(rowBytes * height)];
        fixed (byte* dstPtr = buffer)
        {
            cudaMemcpy2DFromArray(dstPtr, rowBytes, array, 0, 0, rowBytes, height, cudaMemcpyKind.cudaMemcpyDeviceToHost);
        }

        return buffer;
    }
}
