using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed unsafe class TextureLayeredTests
{
    [Theory]
    [InlineData(1.0f, -0.5f, -0.5f, 11.0f)]
    [InlineData(-1.0f, -0.5f, -0.5f, 110.0f)]
    [InlineData(0.5f, 1.0f, -0.5f, 201.0f)]
    [InlineData(0.5f, -1.0f, -0.5f, 311.0f)]
    [InlineData(0.5f, -0.5f, 1.0f, 411.0f)]
    [InlineData(0.5f, -0.5f, -1.0f, 510.0f)]
    [InlineData(1.0f, 1.0f, 1.0f, 0.0f)]
    [InlineData(0.5f, 1.0f, 1.0f, 211.0f)]
    [InlineData(0.0f, 0.0f, 0.0f, 11.0f)]
    public void CubemapFaceSelectionAndTieAndZeroVectorMatchReference(float x, float y, float z, float expected)
    {
        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            normalizedCoords = 1,
        };
        texDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaTextureAddressMode.cudaAddressModeClamp;
        WithCube(BuildNumberedCube(2, 1), layered: false, in texDesc, tex =>
        {
            Assert.Equal(BitConverter.SingleToUInt32Bits(expected), BitConverter.SingleToUInt32Bits(texCubemap<float>(tex, x, y, z)));
        });
    }

    [Fact]
    public void CubemapProjectionAvoidsFloatRoundingAtFaceCenter()
    {
        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            normalizedCoords = 1,
        };
        texDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaTextureAddressMode.cudaAddressModeClamp;
        WithCube(BuildNumberedCube(2, 1), layered: false, in texDesc, tex =>
        {
            // On face 0 (+x): s = -z, t = -y. Setting z = +1e-20 gives s = -1e-20, so u = (1 - 1e-20) / 2 < 0.5 -> u index 0.
            // Setting y = +1e-20 gives t = -1e-20, so v < 0.5 -> v index 0 -> texel 0 (float rounding would give 11).
            Assert.Equal(0.0f, texCubemap<float>(tex, 1.0f, 1e-20f, 1e-20f));
        });
    }

    [Fact]
    public void CubemapLayeredSelectsClampedCubeSlice()
    {
        var data = new float[2 * 6 * 4];
        Array.Copy(BuildNumberedCube(2, 1), 0, data, 0, 24);
        var cube1 = BuildNumberedCube(2, 1);
        for (var i = 0; i < cube1.Length; i++)
        {
            data[24 + i] = cube1[i] + 1000.0f;
        }

        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            normalizedCoords = 1,
        };
        WithCube(data, layered: true, in texDesc, tex =>
        {
            Assert.Equal(11.0f, texCubemapLayered<float>(tex, 1.0f, -0.5f, -0.5f, -2));
            Assert.Equal(11.0f, texCubemapLayered<float>(tex, 1.0f, -0.5f, -0.5f, 0));
            Assert.Equal(1011.0f, texCubemapLayered<float>(tex, 1.0f, -0.5f, -0.5f, 1));
            Assert.Equal(1011.0f, texCubemapLayered<float>(tex, 1.0f, -0.5f, -0.5f, 5));
        });
    }

    [Fact]
    public void SeamlessCubemapConstantOneAndEdgeContinuityAndCornerMean()
    {
        var ones = new float[6 * 4];
        Array.Fill(ones, 1.0f);
        var seamlessDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModeLinear,
            normalizedCoords = 1,
            seamlessCubemap = 1,
        };
        seamlessDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeBorder;
        seamlessDesc.addressMode[1] = cudaTextureAddressMode.cudaAddressModeBorder;
        WithCube(ones, layered: false, in seamlessDesc, tex =>
        {
            float[][] dirs =
            [
                [1.0f, 1.0f, 1.0f],
                [-1.0f, 1.0f, -1.0f],
                [1.0f, 0.0f, -0.9999f],
                [0.9999f, 0.0f, -1.0f],
                [0.0f, 1.0f, 1.0f],
                [0.0f, -1.0f, 0.9999f],
                [0.0f, 0.0f, 0.0f],
            ];
            foreach (var d in dirs)
            {
                Assert.Equal(0x3F800000U, BitConverter.SingleToUInt32Bits(texCubemap<float>(tex, d[0], d[1], d[2])));
            }
        });

        var numbered = BuildNumberedCube(2, 1);
        WithCube(numbered, layered: false, in seamlessDesc, tex =>
        {
            const float maxStep = 600.0f / 256.0f;
            const float eps = 1e-4f;
            AssertEdgeContinuous(tex, 1.0f, 0.0f, -(1.0f - eps), 1.0f - eps, 0.0f, -1.0f, maxStep);
            AssertEdgeContinuous(tex, 1.0f, 0.0f, 1.0f - eps, 1.0f - eps, 0.0f, 1.0f, maxStep);
            AssertEdgeContinuous(tex, -1.0f, 0.0f, 1.0f - eps, -(1.0f - eps), 0.0f, 1.0f, maxStep);
            AssertEdgeContinuous(tex, -1.0f, 0.0f, -(1.0f - eps), -(1.0f - eps), 0.0f, -1.0f, maxStep);
            AssertEdgeContinuous(tex, 1.0f, 1.0f - eps, 0.0f, 1.0f - eps, 1.0f, 0.0f, maxStep);
            AssertEdgeContinuous(tex, 1.0f, -(1.0f - eps), 0.0f, 1.0f - eps, -1.0f, 0.0f, maxStep);
            AssertEdgeContinuous(tex, -1.0f, 1.0f - eps, 0.0f, -(1.0f - eps), 1.0f, 0.0f, maxStep);
            AssertEdgeContinuous(tex, -1.0f, -(1.0f - eps), 0.0f, -(1.0f - eps), -1.0f, 0.0f, maxStep);
            AssertEdgeContinuous(tex, 0.0f, 1.0f, 1.0f - eps, 0.0f, 1.0f - eps, 1.0f, maxStep);
            AssertEdgeContinuous(tex, 0.0f, 1.0f, -(1.0f - eps), 0.0f, 1.0f - eps, -1.0f, maxStep);
            AssertEdgeContinuous(tex, 0.0f, -1.0f, 1.0f - eps, 0.0f, -(1.0f - eps), 1.0f, maxStep);
            AssertEdgeContinuous(tex, 0.0f, -1.0f, -(1.0f - eps), 0.0f, -(1.0f - eps), -1.0f, maxStep);

            // At (1, 1, 1), face 0 (0,0)=0, face 4 (1,0)=401, face 2 (1,1)=211 -> corner mean 204, total 204.
            Assert.Equal(0x434C0000U, BitConverter.SingleToUInt32Bits(texCubemap<float>(tex, 1.0f, 1.0f, 1.0f)));
        });
    }

    private static void AssertEdgeContinuous(
        cudaTextureObject_t tex,
        float x0,
        float y0,
        float z0,
        float x1,
        float y1,
        float z1,
        float maxStep)
    {
        var a = texCubemap<float>(tex, x0, y0, z0);
        var b = texCubemap<float>(tex, x1, y1, z1);
        Assert.True(MathF.Abs(a - b) <= maxStep);
    }

    [Fact]
    public void Gather2DMatchesReferenceRowsAndValidation()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] data2x2 = [1.0f, 2.0f, 4.0f, 8.0f];
        cudaMallocArray(out var arr2x2, in channelDesc, 2, 2, cudaArrayTextureGather);
        cudaTextureObject_t tex2x2 = default;
        try
        {
            fixed (float* address = data2x2)
            {
                cudaMemcpy2DToArray(arr2x2, 0, 0, address, 8, 8, 2, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr2x2;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModePoint };
            texDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
            texDesc.addressMode[1] = cudaTextureAddressMode.cudaAddressModeClamp;
            cudaCreateTextureObject(out tex2x2, in resDesc, in texDesc);

            Assert.Equal(new float4 { x = 4.0f, y = 8.0f, z = 2.0f, w = 1.0f }, tex2Dgather<float4>(tex2x2, 1.0f, 1.0f));
            Assert.Equal(new float4 { x = 1.0f, y = 1.0f, z = 1.0f, w = 1.0f }, tex2Dgather<float4>(tex2x2, 0.0f, 0.0f));
            Assert.Throws<ArgumentException>("comp", () => tex2Dgather<float4>(tex2x2, 1.0f, 1.0f, 1));
            Assert.Throws<ArgumentException>("texObj", () => tex2Dgather<float>(tex2x2, 1.0f, 1.0f));
        }
        finally
        {
            cudaDestroyTextureObject(tex2x2);
            cudaFreeArray(arr2x2);
        }

        AssertGather4x1AndMissingFlag();
    }

    private static void AssertGather4x1AndMissingFlag()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] data4x1 = [1.0f, 2.0f, 4.0f, 8.0f];
        cudaMallocArray(out var arr4x1, in channelDesc, 4, 1, cudaArrayTextureGather);
        cudaTextureObject_t tex4x1 = default;
        try
        {
            fixed (float* address = data4x1)
            {
                cudaMemcpy2DToArray(arr4x1, 0, 0, address, 16, 16, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr4x1;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModePoint };
            cudaCreateTextureObject(out tex4x1, in resDesc, in texDesc);
            Assert.Equal(new float4 { x = 4.0f, y = 8.0f, z = 8.0f, w = 4.0f }, tex2Dgather<float4>(tex4x1, 2.49805f, 0.5f));
        }
        finally
        {
            cudaDestroyTextureObject(tex4x1);
            cudaFreeArray(arr4x1);
        }

        cudaMallocArray(out var noFlag, in channelDesc, 2, 2);
        cudaTextureObject_t noFlagTex = default;
        try
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = noFlag;
            var texDesc = new cudaTextureDesc();
            cudaCreateTextureObject(out noFlagTex, in resDesc, in texDesc);
            Assert.Throws<ArgumentException>("texObj", () => tex2Dgather<float4>(noFlagTex, 1.0f, 1.0f));
        }
        finally
        {
            cudaDestroyTextureObject(noFlagTex);
            cudaFreeArray(noFlag);
        }
    }

    [Fact]
    public void Layered1DAnd2DClampLayerAndIsResidentFormsMatchPlain()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] layered1D = [1.0f, 2.0f, 10.0f, 20.0f];
        cudaMalloc3DArray(out var arr1D, in channelDesc, make_cudaExtent(2, 0, 2), cudaArrayLayered);
        cudaTextureObject_t tex1DObj = default;
        try
        {
            fixed (float* address = layered1D)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, 8, 2, 1),
                    dstArray = arr1D,
                    extent = make_cudaExtent(2, 1, 2),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr1D;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModePoint };
            cudaCreateTextureObject(out tex1DObj, in resDesc, in texDesc);
            Assert.Equal(1.0f, tex1DLayered<float>(tex1DObj, 0.5f, -3));
            Assert.Equal(20.0f, tex1DLayered<float>(tex1DObj, 1.5f, 4));
        }
        finally
        {
            cudaDestroyTextureObject(tex1DObj);
            cudaFreeArray(arr1D);
        }

        AssertLayered2DAndIsResident();
    }

    private static void AssertLayered2DAndIsResident()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] layered2D = [1.0f, 2.0f, 3.0f, 4.0f, 11.0f, 12.0f, 13.0f, 14.0f];
        cudaMalloc3DArray(out var arr2D, in channelDesc, make_cudaExtent(2, 2, 2), cudaArrayLayered | cudaArrayTextureGather);
        cudaTextureObject_t tex2DObj = default;
        try
        {
            fixed (float* address = layered2D)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, 8, 2, 2),
                    dstArray = arr2D,
                    extent = make_cudaExtent(2, 2, 2),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr2D;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
            cudaCreateTextureObject(out tex2DObj, in resDesc, in texDesc);

            Assert.Equal(tex2DLayered<float>(tex2DObj, 0.5f, 0.5f, 1), tex2DLayered<float>(tex2DObj, 0.5f, 0.5f, 4));
            var plainLayered = tex2DLayered<float>(tex2DObj, 0.5f, 0.5f, 4);
            var resLayered = tex2DLayered<float>(tex2DObj, 0.5f, 0.5f, 4, out var residentLayered);
            Assert.True(residentLayered);
            Assert.Equal(BitConverter.SingleToUInt32Bits(plainLayered), BitConverter.SingleToUInt32Bits(resLayered));
        }
        finally
        {
            cudaDestroyTextureObject(tex2DObj);
            cudaFreeArray(arr2D);
        }

        AssertPlainAndResident2DAndGatherAnd3D();
    }

    private static void AssertPlainAndResident2DAndGatherAnd3D()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] data2D = [1.0f, 2.0f, 4.0f, 8.0f];
        cudaMallocArray(out var arr2D, in channelDesc, 2, 2, cudaArrayTextureGather);
        cudaTextureObject_t tex2DObj = default;
        try
        {
            fixed (float* address = data2D)
            {
                cudaMemcpy2DToArray(arr2D, 0, 0, address, 8, 8, 2, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr2D;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
            cudaCreateTextureObject(out tex2DObj, in resDesc, in texDesc);

            var p2 = tex2D<float>(tex2DObj, 0.75f, 1.25f);
            var r2 = tex2D<float>(tex2DObj, 0.75f, 1.25f, out var res2);
            Assert.True(res2);
            Assert.Equal(BitConverter.SingleToUInt32Bits(p2), BitConverter.SingleToUInt32Bits(r2));

            var pg = tex2Dgather<float4>(tex2DObj, 1.0f, 1.0f);
            var rg = tex2Dgather<float4>(tex2DObj, 1.0f, 1.0f, out var resG);
            Assert.True(resG);
            Assert.Equal(pg, rg);
        }
        finally
        {
            cudaDestroyTextureObject(tex2DObj);
            cudaFreeArray(arr2D);
        }

        AssertPlainAndResident3D();
    }

    private static void AssertPlainAndResident3D()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] data3D = [1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f];
        cudaMalloc3DArray(out var arr3D, in channelDesc, make_cudaExtent(2, 2, 2));
        cudaTextureObject_t tex3DObj = default;
        try
        {
            fixed (float* address = data3D)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, 8, 2, 2),
                    dstArray = arr3D,
                    extent = make_cudaExtent(2, 2, 2),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr3D;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
            cudaCreateTextureObject(out tex3DObj, in resDesc, in texDesc);

            var p3 = tex3D<float>(tex3DObj, 0.75f, 1.0f, 1.25f);
            var r3 = tex3D<float>(tex3DObj, 0.75f, 1.0f, 1.25f, out var res3);
            Assert.True(res3);
            Assert.Equal(BitConverter.SingleToUInt32Bits(p3), BitConverter.SingleToUInt32Bits(r3));
        }
        finally
        {
            cudaDestroyTextureObject(tex3DObj);
            cudaFreeArray(arr3D);
        }
    }

    private static float[] BuildNumberedCube(int size, int cubes)
    {
        var data = new float[cubes * 6 * size * size];
        for (var face = 0; face < 6; face++)
        {
            for (var v = 0; v < size; v++)
            {
                for (var u = 0; u < size; u++)
                {
                    data[(face * size * size) + (v * size) + u] = (face * 100.0f) + (v * 10.0f) + u;
                }
            }
        }

        return data;
    }

    private static void WithCube(float[] data, bool layered, in cudaTextureDesc texDesc, Action<cudaTextureObject_t> action)
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        var depth = (nuint)(data.Length / 4);
        var flags = layered ? cudaArrayCubemap | cudaArrayLayered : cudaArrayCubemap;
        cudaMalloc3DArray(out var array, in channelDesc, make_cudaExtent(2, 2, depth), flags);
        cudaTextureObject_t tex = default;
        try
        {
            fixed (float* address = data)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, 8, 2, 2),
                    dstArray = array,
                    extent = make_cudaExtent(2, 2, depth),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            action(tex);
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }
}
