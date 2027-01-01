using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed unsafe class TextureLevelTests
{
    private static ReadOnlySpan<uint> ExpectedSrgbBits =>
    [
        0x00000000, 0x399F22B4, 0x3A1F22B4, 0x3A6EB40E, 0x3A9F22B4, 0x3AC6EB61, 0x3AEEB40E, 0x3B0B3E5D,
        0x3B1F22B4, 0x3B33070A, 0x3B46EB61, 0x3B5B518E, 0x3B70F18F, 0x3B83E1C6, 0x3B8FE616, 0x3B9C87FD,
        0x3BA9C9B6, 0x3BB7AD6F, 0x3BC6354A, 0x3BD56360, 0x3BE539C1, 0x3BF5BA71, 0x3C0373B6, 0x3C0C6153,
        0x3C15A705, 0x3C1F45BE, 0x3C293E6B, 0x3C3391F7, 0x3C3E4149, 0x3C494D44, 0x3C54B6C9, 0x3C607EB4,
        0x3C6CA5DF, 0x3C792D22, 0x3C830AA9, 0x3C89AF9F, 0x3C9085DC, 0x3C978DC6, 0x3C9EC7C2, 0x3CA63433,
        0x3CADD37D, 0x3CB5A602, 0x3CBDAC21, 0x3CC5E63A, 0x3CCE54AC, 0x3CD6F7D5, 0x3CDFD010, 0x3CE8DDBA,
        0x3CF2212D, 0x3CFB9AC3, 0x3D02A56A, 0x3D0798DD, 0x3D0CA7E6, 0x3D11D2AF, 0x3D171964, 0x3D1C7C30,
        0x3D21FB3C, 0x3D2796B2, 0x3D2D4EBB, 0x3D332381, 0x3D39152B, 0x3D3F23E4, 0x3D454FD2, 0x3D4B991D,
        0x3D51FFEC, 0x3D588468, 0x3D5F26B6, 0x3D65E6FD, 0x3D6CC563, 0x3D73C20E, 0x3D7ADD24, 0x3D810B65,
        0x3D84B793, 0x3D88732E, 0x3D8C3E48, 0x3D9018F4, 0x3D940344, 0x3D97FD49, 0x3D9C0715, 0x3DA020BA,
        0x3DA44A4A, 0x3DA883D6, 0x3DACCD6F, 0x3DB12727, 0x3DB5910F, 0x3DBA0B38, 0x3DBE95B3, 0x3DC33090,
        0x3DC7DBE0, 0x3DCC97B4, 0x3DD1641D, 0x3DD6412B, 0x3DDB2EEE, 0x3DE02D76, 0x3DE53CD4, 0x3DEA5D18,
        0x3DEF8E51, 0x3DF4D090, 0x3DFA23E5, 0x3DFF885E, 0x3E027F06, 0x3E05427F, 0x3E080EA2, 0x3E0AE377,
        0x3E0DC104, 0x3E10A753, 0x3E13966A, 0x3E168E51, 0x3E198F0F, 0x3E1C98AC, 0x3E1FAB30, 0x3E22C6A1,
        0x3E25EB07, 0x3E29186A, 0x3E2C4ED0, 0x3E2F8E42, 0x3E32D6C5, 0x3E362862, 0x3E39831F, 0x3E3CE703,
        0x3E405417, 0x3E43CA60, 0x3E4749E6, 0x3E4AD2AF, 0x3E4E64C3, 0x3E520029, 0x3E55A4E7, 0x3E595305,
        0x3E5D0A89, 0x3E60CB7A, 0x3E6495DF, 0x3E6869BE, 0x3E6C471F, 0x3E702E07, 0x3E741E7E, 0x3E78188B,
        0x3E7C1C33, 0x3E8014BF, 0x3E822039, 0x3E84308B, 0x3E8645B8, 0x3E885FC3, 0x3E8A7EB0, 0x3E8CA281,
        0x3E8ECB3B, 0x3E90F8DF, 0x3E932B72, 0x3E9562F6, 0x3E979F6F, 0x3E99E0E0, 0x3E9C274C, 0x3E9E72B6,
        0x3EA0C321, 0x3EA31890, 0x3EA57307, 0x3EA7D288, 0x3EAA3716, 0x3EACA0B6, 0x3EAF0F68, 0x3EB18332,
        0x3EB3FC15, 0x3EB67A14, 0x3EB8FD34, 0x3EBB8576, 0x3EBE12DE, 0x3EC0A56E, 0x3EC33D2A, 0x3EC5DA14,
        0x3EC87C30, 0x3ECB2380, 0x3ECDD008, 0x3ED081CA, 0x3ED338C9, 0x3ED5F508, 0x3ED8B68A, 0x3EDB7D52,
        0x3EDE4963, 0x3EE11ABF, 0x3EE3F169, 0x3EE6CD65, 0x3EE9AEB5, 0x3EEC955B, 0x3EEF815C, 0x3EF272B8,
        0x3EF56974, 0x3EF86593, 0x3EFB6716, 0x3EFE6E00, 0x3F00BD2B, 0x3F02460C, 0x3F03D1A5, 0x3F055FF7,
        0x3F06F104, 0x3F0884CD, 0x3F0A1B54, 0x3F0BB499, 0x3F0D509F, 0x3F0EEF65, 0x3F1090EF, 0x3F12353D,
        0x3F13DC50, 0x3F15862A, 0x3F1732CC, 0x3F18E237, 0x3F1A946E, 0x3F1C4970, 0x3F1E0140, 0x3F1FBBDE,
        0x3F21794D, 0x3F23398C, 0x3F24FC9F, 0x3F26C285, 0x3F288B41, 0x3F2A56D2, 0x3F2C253C, 0x3F2DF67F,
        0x3F2FCA9C, 0x3F31A194, 0x3F337B6A, 0x3F35581D, 0x3F3737B0, 0x3F391A24, 0x3F3AFF7A, 0x3F3CE7B2,
        0x3F3ED2CF, 0x3F40C0D2, 0x3F42B1BC, 0x3F44A58E, 0x3F469C49, 0x3F4895EF, 0x3F4A9280, 0x3F4C91FF,
        0x3F4E946C, 0x3F5099C9, 0x3F52A216, 0x3F54AD56, 0x3F56BB88, 0x3F58CCAF, 0x3F5AE0CC, 0x3F5CF7DF,
        0x3F5F11EA, 0x3F612EEF, 0x3F634EEE, 0x3F6571E9, 0x3F6797E0, 0x3F69C0D5, 0x3F6BECCA, 0x3F6E1BBF,
        0x3F704DB5, 0x3F7282AE, 0x3F74BAAB, 0x3F76F5AE, 0x3F7933B6, 0x3F7B74C6, 0x3F7DB8DE, 0x3F800000,
    ];

    [Theory]
    [InlineData(cudaTextureFilterMode.cudaFilterModePoint, 0.5f, 0.0f, 99.0f, 0x40400000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 0.5f, 0.0f, 99.0f, 0x40000000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 1.25f, 0.0f, 99.0f, 0x40900000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 1.3f, 0.0f, 99.0f, 0x4099C000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, -1.0f, 0.0f, 99.0f, 0x3F800000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 99.0f, 0.0f, 99.0f, 0x41100000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 0.0f, 1.0f, 99.0f, 0x40400000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 2.0f, 0.0f, 0.5f, 0x40000000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, float.NaN, 0.0f, 99.0f, 0x3F800000U)]
    [InlineData(cudaTextureFilterMode.cudaFilterModeLinear, 2.0f, 0.0f, 0.0f, 0x3F800000U)]
    public void Lod1DMatchesReferenceRows(
        cudaTextureFilterMode mipFilter,
        float level,
        float bias,
        float maxClamp,
        uint expectedBits)
    {
        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            mipmapFilterMode = mipFilter,
            mipmapLevelBias = bias,
            minMipmapLevelClamp = 0.0f,
            maxMipmapLevelClamp = maxClamp,
            normalizedCoords = 1,
        };
        WithMip1D(texDesc, tex =>
        {
            Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(tex1DLod<float>(tex, 0.5f, level)));
        });
    }

    [Theory]
    [InlineData(0.5f, 0.0f, 0x40400000U)]
    [InlineData(0.25f, 1.0f, 0x41100000U)]
    [InlineData(0.0f, 0.0f, 0x3F800000U)]
    public void Grad1DMatchesReferenceRows(float dx, float dy, uint expectedBits)
    {
        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            mipmapFilterMode = cudaTextureFilterMode.cudaFilterModeLinear,
            maxMipmapLevelClamp = 99.0f,
            normalizedCoords = 1,
        };
        WithMip1D(texDesc, tex =>
        {
            Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(tex1DGrad<float>(tex, 0.5f, dx, dy)));
        });
    }

    [Fact]
    public void PlainTex1DOnMipmappedUsesLevelZeroAndAnisotropyIsIsotropic()
    {
        var isoDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            mipmapFilterMode = cudaTextureFilterMode.cudaFilterModeLinear,
            minMipmapLevelClamp = 0.0f,
            maxMipmapLevelClamp = 99.0f,
            mipmapLevelBias = 0.0f,
            normalizedCoords = 1,
            maxAnisotropy = 1,
            disableTrilinearOptimization = 0,
        };
        WithMip1D(isoDesc, tex =>
        {
            Assert.Equal(0x3F800000U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 0.5f)));
        });

        var anisoDesc = isoDesc;
        anisoDesc.maxAnisotropy = 16;
        anisoDesc.disableTrilinearOptimization = 1;
        WithMip1D(isoDesc, isoTex =>
        {
            WithMip1D(anisoDesc, anisoTex =>
            {
                var a = BitConverter.SingleToUInt32Bits(tex1DLod<float>(isoTex, 0.5f, 1.3f));
                var b = BitConverter.SingleToUInt32Bits(tex1DLod<float>(anisoTex, 0.5f, 1.3f));
                Assert.Equal(a, b);
            });
        });
    }

    [Fact]
    public void NonMipmappedIgnoresLevelAndGradients()
    {
        float[] data = [1.0f, 2.0f, 4.0f, 8.0f];
        var channelDesc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var array, in channelDesc, 4);
        cudaTextureObject_t tex = default;
        try
        {
            fixed (float* address = data)
            {
                cudaMemcpy2DToArray(array, 0, 0, address, 16, 16, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModePoint };
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            var expected = BitConverter.SingleToUInt32Bits(2.0f);
            Assert.Equal(expected, BitConverter.SingleToUInt32Bits(tex1DLod<float>(tex, 1.5f, 99.0f)));
            Assert.Equal(expected, BitConverter.SingleToUInt32Bits(tex1DGrad<float>(tex, 1.5f, 100.0f, 200.0f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void SrgbMatchesAll256TableEntriesAndLeavesAlphaLinear()
    {
        var bytes = new byte[256];
        for (var i = 0; i < 256; i++)
        {
            bytes[i] = (byte)i;
        }

        var u8Desc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X1);
        cudaMallocArray(out var arr1D, in u8Desc, 256);
        cudaTextureObject_t tex1DObj = default;
        try
        {
            fixed (byte* address = bytes)
            {
                cudaMemcpy2DToArray(arr1D, 0, 0, address, 256, 256, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr1D;
            var texDesc = new cudaTextureDesc { sRGB = 1, filterMode = cudaTextureFilterMode.cudaFilterModePoint };
            cudaCreateTextureObject(out tex1DObj, in resDesc, in texDesc);
            for (var i = 0; i < 256; i++)
            {
                Assert.Equal(ExpectedSrgbBits[i], BitConverter.SingleToUInt32Bits(tex1D<float>(tex1DObj, i + 0.5f)));
            }

            Assert.Equal(0x3B46EB61U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex1DObj, 10.5f)));
            Assert.Equal(0x3B5B518EU, BitConverter.SingleToUInt32Bits(tex1D<float>(tex1DObj, 11.5f)));
            Assert.Equal(0x3E5D0A89U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex1DObj, 128.5f)));
            Assert.Equal(0x3F00BD2BU, BitConverter.SingleToUInt32Bits(tex1D<float>(tex1DObj, 188.5f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex1DObj);
            cudaFreeArray(arr1D);
        }

        AssertSrgbAlphaUnconverted();
    }

    [Fact]
    public void Mipmapped2DAnd3DLodGradAndIsResidentWork()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            mipmapFilterMode = cudaTextureFilterMode.cudaFilterModeLinear,
            maxMipmapLevelClamp = 99.0f,
            normalizedCoords = 1,
        };
        cudaMallocMipmappedArray(out var mip2D, in channelDesc, make_cudaExtent(4, 4, 0), 3);
        cudaTextureObject_t tex2DObj = default;
        try
        {
            FillMip2D(mip2D, 4, 1.0f, 3.0f, 9.0f);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mip2D;
            cudaCreateTextureObject(out tex2DObj, in resDesc, in texDesc);

            Assert.Equal(0x40000000U, BitConverter.SingleToUInt32Bits(tex2DLod<float>(tex2DObj, 0.5f, 0.5f, 0.5f)));
            Assert.Equal(0x40000000U, BitConverter.SingleToUInt32Bits(tex2DLod<float>(tex2DObj, 0.5f, 0.5f, 0.5f, out var rLod2)));
            Assert.True(rLod2);
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(tex2DGrad<float>(tex2DObj, 0.5f, 0.5f, new float2 { x = 0.5f }, default)));
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(tex2DGrad<float>(tex2DObj, 0.5f, 0.5f, new float2 { x = 0.5f }, default, out var rGrad2)));
            Assert.True(rGrad2);
        }
        finally
        {
            cudaDestroyTextureObject(tex2DObj);
            cudaFreeMipmappedArray(mip2D);
        }

        AssertMipmapped3D(channelDesc, texDesc);
    }

    [Fact]
    public void MipmappedLayeredAndCubemapLodAndGradWork()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        var texDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            mipmapFilterMode = cudaTextureFilterMode.cudaFilterModeLinear,
            maxMipmapLevelClamp = 99.0f,
            normalizedCoords = 1,
        };
        AssertMipmappedLayered1D(channelDesc, texDesc);
        AssertMipmappedLayered2D(channelDesc, texDesc);
        AssertMipmappedCubemaps(channelDesc, texDesc);
    }

    private static void AssertSrgbAlphaUnconverted()
    {
        var desc = cudaCreateChannelDesc<uchar4>();
        uchar4[] data = [new uchar4 { x = 128, y = 128, z = 128, w = 128 }];
        cudaMallocArray(out var array, in desc, 1);
        cudaTextureObject_t tex = default;
        try
        {
            fixed (uchar4* address = data)
            {
                cudaMemcpy2DToArray(array, 0, 0, address, 4, 4, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            var texDesc = new cudaTextureDesc
            {
                sRGB = 1,
                readMode = cudaTextureReadMode.cudaReadModeNormalizedFloat,
                filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            };
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            var got = tex1D<float4>(tex, 0.5f);
            Assert.Equal(0x3E5D0A89U, BitConverter.SingleToUInt32Bits(got.x));
            Assert.Equal(0x3E5D0A89U, BitConverter.SingleToUInt32Bits(got.y));
            Assert.Equal(0x3E5D0A89U, BitConverter.SingleToUInt32Bits(got.z));
            Assert.Equal(0x3F008081U, BitConverter.SingleToUInt32Bits(got.w));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    private static void AssertMipmapped3D(cudaChannelFormatDesc channelDesc, cudaTextureDesc texDesc)
    {
        cudaMallocMipmappedArray(out var mip3D, in channelDesc, make_cudaExtent(4, 4, 4), 3);
        cudaTextureObject_t tex3DObj = default;
        try
        {
            FillMip3D(mip3D);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mip3D;
            cudaCreateTextureObject(out tex3DObj, in resDesc, in texDesc);
            Assert.Equal(0x40900000U, BitConverter.SingleToUInt32Bits(tex3DLod<float>(tex3DObj, 0.5f, 0.5f, 0.5f, 1.25f)));
            Assert.Equal(0x40900000U, BitConverter.SingleToUInt32Bits(tex3DLod<float>(tex3DObj, 0.5f, 0.5f, 0.5f, 1.25f, out var rLod3)));
            Assert.True(rLod3);
            Assert.Equal(0x41100000U, BitConverter.SingleToUInt32Bits(tex3DGrad<float>(tex3DObj, 0.5f, 0.5f, 0.5f, new float4 { z = 1.0f }, default)));
            Assert.Equal(0x41100000U, BitConverter.SingleToUInt32Bits(tex3DGrad<float>(tex3DObj, 0.5f, 0.5f, 0.5f, new float4 { z = 1.0f }, default, out var rGrad3)));
            Assert.True(rGrad3);
        }
        finally
        {
            cudaDestroyTextureObject(tex3DObj);
            cudaFreeMipmappedArray(mip3D);
        }
    }

    private static void AssertMipmappedLayered1D(cudaChannelFormatDesc channelDesc, cudaTextureDesc texDesc)
    {
        cudaMallocMipmappedArray(out var mip, in channelDesc, make_cudaExtent(4, 0, 2), 3, cudaArrayLayered);
        cudaTextureObject_t tex = default;
        try
        {
            FillMipLayered1D(mip);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mip;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(tex1DLayeredLod<float>(tex, 0.5f, 0, 1.0f)));
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(tex1DLayeredGrad<float>(tex, 0.5f, 0, 0.5f, 0.0f)));
            Assert.Equal(BitConverter.SingleToUInt32Bits(13.0f), BitConverter.SingleToUInt32Bits(tex1DLayeredLod<float>(tex, 0.5f, 1, 1.0f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeMipmappedArray(mip);
        }
    }

    private static void AssertMipmappedLayered2D(cudaChannelFormatDesc channelDesc, cudaTextureDesc texDesc)
    {
        cudaMallocMipmappedArray(out var mip, in channelDesc, make_cudaExtent(4, 4, 2), 3, cudaArrayLayered);
        cudaTextureObject_t tex = default;
        try
        {
            FillMipLayered2D(mip);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mip;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(tex2DLayeredLod<float>(tex, 0.5f, 0.5f, 0, 1.0f)));
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(tex2DLayeredLod<float>(tex, 0.5f, 0.5f, 0, 1.0f, out var rLod)));
            Assert.True(rLod);
            Assert.Equal(0x41100000U, BitConverter.SingleToUInt32Bits(tex2DLayeredGrad<float>(tex, 0.5f, 0.5f, 0, new float2 { y = 1.0f }, default)));
            Assert.Equal(0x41100000U, BitConverter.SingleToUInt32Bits(tex2DLayeredGrad<float>(tex, 0.5f, 0.5f, 0, new float2 { y = 1.0f }, default, out var rGrad)));
            Assert.True(rGrad);
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeMipmappedArray(mip);
        }
    }

    private static void AssertMipmappedCubemaps(cudaChannelFormatDesc channelDesc, cudaTextureDesc texDesc)
    {
        cudaMallocMipmappedArray(out var mipCube, in channelDesc, make_cudaExtent(4, 4, 6), 3, cudaArrayCubemap);
        cudaTextureObject_t cubeTex = default;
        try
        {
            FillMipCube(mipCube, 6);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mipCube;
            cudaCreateTextureObject(out cubeTex, in resDesc, in texDesc);
            // Direction (1, 0, 0): face 0, m = 1, s = -z, t = -y. dx = (0, 0, 1) -> ds = -1, dt = 0; px = (-1 * 4) / 2 = -2 -> rho2 = 4 -> L = 1.
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(texCubemapLod<float>(cubeTex, 1.0f, 0.0f, 0.0f, 1.0f)));
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(texCubemapGrad<float>(cubeTex, 1.0f, 0.0f, 0.0f, new float4 { z = 1.0f }, default)));
            // Direction (1, 1, 0): face 0, m = 1, s = 0, t = -1. dx = (4, 0, 1) -> ds = -1, dt = 0, dm = 4. By the quotient rule
            // the step in texels is (-1 - 0 * 4, 0 + 1 * 4) * 4 / 2 = (-2, 8) -> rho2 = 68 -> L = 3.04, so the last level.
            Assert.Equal(9.0f, texCubemapGrad<float>(cubeTex, 1.0f, 1.0f, 0.0f, new float4 { x = 4.0f, z = 1.0f }, default));
            // Direction (-1, 0.5, 0): face 1, m = 1, s = 0, t = -0.5. dx = (2, 1, 0) -> ds = 0, dt = -1, dm = -2, so the step is
            // (0, -1 - 0.5 * 2) * 2 = (0, -4) -> L = 2. Without dm it would be 1, and with the other sign of dm no step at all.
            Assert.Equal(9.0f, texCubemapGrad<float>(cubeTex, -1.0f, 0.5f, 0.0f, new float4 { x = 2.0f, y = 1.0f }, default));
            // On every face: a step along the direction itself stays at the same point of the face.
            foreach (var (x, y, z) in new[]
            {
                (1.0f, 0.5f, 0.25f), (-1.0f, 0.5f, 0.25f), (0.5f, 1.0f, 0.25f), (0.5f, -1.0f, 0.25f), (0.5f, 0.25f, 1.0f), (0.5f, 0.25f, -1.0f),
            })
            {
                var along = new float4 { x = 4.0f * x, y = 4.0f * y, z = 4.0f * z };
                Assert.Equal(1.0f, texCubemapGrad<float>(cubeTex, x, y, z, along, along));
            }
        }
        finally
        {
            cudaDestroyTextureObject(cubeTex);
            cudaFreeMipmappedArray(mipCube);
        }

        cudaMallocMipmappedArray(out var mipLayeredCube, in channelDesc, make_cudaExtent(4, 4, 12), 3, cudaArrayCubemap | cudaArrayLayered);
        cudaTextureObject_t layeredCubeTex = default;
        try
        {
            FillMipCube(mipLayeredCube, 12);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mipLayeredCube;
            cudaCreateTextureObject(out layeredCubeTex, in resDesc, in texDesc);
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(texCubemapLayeredLod<float>(layeredCubeTex, 1.0f, 0.0f, 0.0f, 0, 1.0f)));
            Assert.Equal(0x40400000U, BitConverter.SingleToUInt32Bits(texCubemapLayeredGrad<float>(layeredCubeTex, 1.0f, 0.0f, 0.0f, 0, new float4 { z = 1.0f }, default)));
            Assert.Equal(BitConverter.SingleToUInt32Bits(103.0f), BitConverter.SingleToUInt32Bits(texCubemapLayeredLod<float>(layeredCubeTex, 1.0f, 0.0f, 0.0f, 1, 1.0f)));
            Assert.Equal(BitConverter.SingleToUInt32Bits(103.0f), BitConverter.SingleToUInt32Bits(texCubemapLayeredGrad<float>(layeredCubeTex, 1.0f, 0.0f, 0.0f, 1, new float4 { z = 1.0f }, default)));
            Assert.Equal(109.0f, texCubemapLayeredGrad<float>(layeredCubeTex, -1.0f, 0.5f, 0.0f, 1, new float4 { x = 2.0f, y = 1.0f }, default));
        }
        finally
        {
            cudaDestroyTextureObject(layeredCubeTex);
            cudaFreeMipmappedArray(mipLayeredCube);
        }
    }

    private static void WithMip1D(cudaTextureDesc texDesc, Action<cudaTextureObject_t> action)
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        cudaMallocMipmappedArray(out var mip, in channelDesc, make_cudaExtent(4, 0, 0), 3);
        cudaTextureObject_t tex = default;
        try
        {
            float[] levelValues = [1.0f, 3.0f, 9.0f];
            int[] sizes = [4, 2, 1];
            for (var lvl = 0; lvl < 3; lvl++)
            {
                cudaGetMipmappedArrayLevel(out var arr, mip, (uint)lvl);
                var data = new float[sizes[lvl]];
                Array.Fill(data, levelValues[lvl]);
                var bytes = (nuint)(data.Length * sizeof(float));
                fixed (float* address = data)
                {
                    cudaMemcpy2DToArray(arr, 0, 0, address, bytes, bytes, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
                }
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mip;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            action(tex);
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeMipmappedArray(mip);
        }
    }

    private static void FillMip2D(cudaMipmappedArray_t mip, int baseSize, float v0, float v1, float v2)
    {
        float[] vals = [v0, v1, v2];
        for (var lvl = 0; lvl < 3; lvl++)
        {
            var size = Math.Max(1, baseSize >> lvl);
            cudaGetMipmappedArrayLevel(out var arr, mip, (uint)lvl);
            var data = new float[size * size];
            Array.Fill(data, vals[lvl]);
            var rowBytes = (nuint)(size * sizeof(float));
            fixed (float* address = data)
            {
                cudaMemcpy2DToArray(arr, 0, 0, address, rowBytes, rowBytes, (nuint)size, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }
        }
    }

    private static void FillMip3D(cudaMipmappedArray_t mip)
    {
        int[] sizes = [4, 2, 1];
        float[] vals = [1.0f, 3.0f, 9.0f];
        for (var lvl = 0; lvl < 3; lvl++)
        {
            var size = sizes[lvl];
            cudaGetMipmappedArrayLevel(out var arr, mip, (uint)lvl);
            var data = new float[size * size * size];
            Array.Fill(data, vals[lvl]);
            fixed (float* address = data)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, (nuint)(size * sizeof(float)), (nuint)size, (nuint)size),
                    dstArray = arr,
                    extent = make_cudaExtent((nuint)size, (nuint)size, (nuint)size),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }
        }
    }

    private static void FillMipLayered1D(cudaMipmappedArray_t mip)
    {
        int[] sizes = [4, 2, 1];
        float[] baseVals = [1.0f, 3.0f, 9.0f];
        for (var lvl = 0; lvl < 3; lvl++)
        {
            var size = sizes[lvl];
            cudaGetMipmappedArrayLevel(out var arr, mip, (uint)lvl);
            var data = new float[size * 2];
            Array.Fill(data, baseVals[lvl], 0, size);
            Array.Fill(data, baseVals[lvl] + 10.0f, size, size);
            fixed (float* address = data)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, (nuint)(size * sizeof(float)), (nuint)size, 1),
                    dstArray = arr,
                    extent = make_cudaExtent((nuint)size, 1, 2),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }
        }
    }

    private static void FillMipLayered2D(cudaMipmappedArray_t mip)
    {
        int[] sizes = [4, 2, 1];
        float[] vals = [1.0f, 3.0f, 9.0f];
        for (var lvl = 0; lvl < 3; lvl++)
        {
            var size = sizes[lvl];
            cudaGetMipmappedArrayLevel(out var arr, mip, (uint)lvl);
            var data = new float[size * size * 2];
            Array.Fill(data, vals[lvl]);
            fixed (float* address = data)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, (nuint)(size * sizeof(float)), (nuint)size, (nuint)size),
                    dstArray = arr,
                    extent = make_cudaExtent((nuint)size, (nuint)size, 2),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }
        }
    }

    [Fact]
    public void LinearMipmapAndSpatialFilterRoundOnceTogether()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        cudaMallocMipmappedArray(out var mip, in channelDesc, make_cudaExtent(4, 0, 0), 2);
        cudaTextureObject_t tex = default;
        try
        {
            float[] level0 = [0.1f, 0.3f, 0.1f, 0.3f];
            float[] level1 = [0.1f, 0.3f];
            cudaGetMipmappedArrayLevel(out var arr0, mip, 0);
            cudaGetMipmappedArrayLevel(out var arr1, mip, 1);
            fixed (float* address0 = level0)
            {
                cudaMemcpy2DToArray(arr0, 0, 0, address0, 16, 16, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            fixed (float* address1 = level1)
            {
                cudaMemcpy2DToArray(arr1, 0, 0, address1, 8, 8, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeMipmappedArray };
            resDesc.res.mipmap.mipmap = mip;
            var texDesc = new cudaTextureDesc
            {
                filterMode = cudaTextureFilterMode.cudaFilterModeLinear,
                mipmapFilterMode = cudaTextureFilterMode.cudaFilterModeLinear,
                maxMipmapLevelClamp = 99.0f,
                normalizedCoords = 1,
            };
            texDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.Equal(0x3DEB14CDU, BitConverter.SingleToUInt32Bits(tex1DLod<float>(tex, 0.1435546875f, 0.00390625f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeMipmappedArray(mip);
        }
    }

    private static void FillMipCube(cudaMipmappedArray_t mip, int depth)
    {
        int[] sizes = [4, 2, 1];
        float[] vals = [1.0f, 3.0f, 9.0f];
        for (var lvl = 0; lvl < 3; lvl++)
        {
            var size = sizes[lvl];
            cudaGetMipmappedArrayLevel(out var arr, mip, (uint)lvl);
            var data = new float[size * size * depth];
            var faceElems = size * size * 6;
            Array.Fill(data, vals[lvl], 0, Math.Min(faceElems, data.Length));
            if (depth > 6)
            {
                Array.Fill(data, vals[lvl] + 100.0f, faceElems, data.Length - faceElems);
            }

            fixed (float* address = data)
            {
                var parms = new cudaMemcpy3DParms
                {
                    srcPtr = make_cudaPitchedPtr(address, (nuint)(size * sizeof(float)), (nuint)size, (nuint)size),
                    dstArray = arr,
                    extent = make_cudaExtent((nuint)size, (nuint)size, (nuint)depth),
                    kind = cudaMemcpyKind.cudaMemcpyHostToDevice,
                };
                cudaMemcpy3D(in parms);
            }
        }
    }
}
