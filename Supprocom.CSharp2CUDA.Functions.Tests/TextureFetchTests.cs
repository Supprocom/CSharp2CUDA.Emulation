using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed unsafe class TextureFetchTests
{
    private static readonly float[] Base1D = [1.0f, 2.0f, 4.0f, 8.0f];

    [Theory]
    [InlineData(1.5f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeClamp, 0, 0x40000000U)]
    [InlineData(2.0f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeClamp, 0, 0x40400000U)]
    [InlineData(1.8f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeClamp, 0, 0x40268000U)]
    [InlineData(2.49805f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeClamp, 0, 0x40800000U)]
    [InlineData(-0.25f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeWrap, 1, 0x41000000U)]
    [InlineData(1.25f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeWrap, 1, 0x40000000U)]
    [InlineData(1.125f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeMirror, 1, 0x41000000U)]
    [InlineData(1.25f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeMirror, 1, 0x41000000U)]
    [InlineData(-0.125f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeMirror, 1, 0x3F800000U)]
    [InlineData(-3.0f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeClamp, 0, 0x3F800000U)]
    [InlineData(9.0f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeClamp, 0, 0x41000000U)]
    [InlineData(4.0f, cudaTextureFilterMode.cudaFilterModePoint, cudaTextureAddressMode.cudaAddressModeBorder, 0, 0x00000000U)]
    [InlineData(0.25f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeBorder, 0, 0x3F400000U)]
    [InlineData(4.0f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeBorder, 0, 0x40800000U)]
    [InlineData(0.0f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeWrap, 1, 0x40900000U)]
    [InlineData(0.0f, cudaTextureFilterMode.cudaFilterModeLinear, cudaTextureAddressMode.cudaAddressModeMirror, 1, 0x3F800000U)]
    public void Base1DFetchMatchesReferenceRows(
        float x,
        cudaTextureFilterMode filterMode,
        cudaTextureAddressMode addressMode,
        int normalized,
        uint expectedBits)
    {
        var texDesc = new cudaTextureDesc
        {
            filterMode = filterMode,
            normalizedCoords = normalized,
        };
        texDesc.addressMode[0] = addressMode;
        WithArray1D(Base1D, texDesc, tex =>
        {
            var got = tex1D<float>(tex, x);
            Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(got));
        });
    }

    [Fact]
    public void DescriptorIsSnapshotNotReference()
    {
        var desc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
        };
        desc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
        var channelDesc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var array, in channelDesc, (nuint)Base1D.Length);
        cudaTextureObject_t tex = default;
        try
        {
            Copy1DFloat(array, Base1D);
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            cudaCreateTextureObject(out tex, in resDesc, in desc);
            desc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeBorder;
            Assert.Equal(0x41000000U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 9.0f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    [Fact]
    public void ZeroWeightInfinityDoesNotProduceNaN()
    {
        float[] data = [1.0f, float.PositiveInfinity];
        var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
        WithArray1D(data, texDesc, tex =>
        {
            Assert.Equal(0x3F800000U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 0.5f)));
        });
    }

    [Fact]
    public void WeightedSumRoundsOnceNotInFloatSteps()
    {
        float[] data = [0.1f, 0.3f];
        var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
        WithArray1D(data, texDesc, tex =>
        {
            Assert.Equal(0x3DCE6667U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 0.50390625f)));
        });
    }

    [Fact]
    public void SpecialWeightedSumRulesAndSignedZero()
    {
        float[] bothInf = [float.PositiveInfinity, float.NegativeInfinity];
        var linearDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
        WithArray1D(bothInf, linearDesc, tex =>
        {
            Assert.True(float.IsNaN(tex1D<float>(tex, 1.0f)));
        });

        float[] posInf = [1.0f, float.PositiveInfinity];
        WithArray1D(posInf, linearDesc, tex =>
        {
            Assert.Equal(0x7F800000U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 1.0f)));
        });

        float[] allNegZero = [-0.0f, -0.0f];
        WithArray1D(allNegZero, linearDesc, tex =>
        {
            Assert.Equal(0x80000000U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 1.0f)));
        });

        float[] mixedZero = [-0.0f, +0.0f];
        WithArray1D(mixedZero, linearDesc, tex =>
        {
            Assert.Equal(0x00000000U, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 1.0f)));
        });
    }

    [Fact]
    public void Linear2DAndPitch2DAnd3DMatchReferenceRows()
    {
        float[] data2D = [1.0f, 2.0f, 4.0f, 8.0f];
        var channelDesc = cudaCreateChannelDesc<float>();
        var linearDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };

        cudaMallocArray(out var arr2D, in channelDesc, 2, 2);
        cudaTextureObject_t tex2DObj = default;
        try
        {
            fixed (float* address = data2D)
            {
                cudaMemcpy2DToArray(arr2D, 0, 0, address, 8, 8, 2, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = arr2D;
            cudaCreateTextureObject(out tex2DObj, in resDesc, in linearDesc);
            Assert.Equal(0x40820000U, BitConverter.SingleToUInt32Bits(tex2D<float>(tex2DObj, 0.75f, 1.25f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex2DObj);
            cudaFreeArray(arr2D);
        }

        AssertPitch2DAnd3D();
    }

    private static void AssertPitch2DAnd3D()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        var linearDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
        float[] pitched = [1.0f, 2.0f, 99.0f, 100.0f, 4.0f, 8.0f, 101.0f, 102.0f];
        cudaTextureObject_t pitchTex = default;
        fixed (float* address = pitched)
        {
            try
            {
                var pitchRes = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypePitch2D };
                pitchRes.res.pitch2D.devPtr = address;
                pitchRes.res.pitch2D.desc = channelDesc;
                pitchRes.res.pitch2D.width = 2;
                pitchRes.res.pitch2D.height = 2;
                pitchRes.res.pitch2D.pitchInBytes = 16;
                cudaCreateTextureObject(out pitchTex, in pitchRes, in linearDesc);
                Assert.Equal(0x40820000U, BitConverter.SingleToUInt32Bits(tex2D<float>(pitchTex, 0.75f, 1.25f)));
            }
            finally
            {
                cudaDestroyTextureObject(pitchTex);
            }
        }

        Assert3DLinear(channelDesc, linearDesc);
    }

    private static void Assert3DLinear(cudaChannelFormatDesc channelDesc, cudaTextureDesc linearDesc)
    {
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
            cudaCreateTextureObject(out tex3DObj, in resDesc, in linearDesc);
            Assert.Equal(0x42192000U, BitConverter.SingleToUInt32Bits(tex3D<float>(tex3DObj, 0.75f, 1.0f, 1.25f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex3DObj);
            cudaFreeArray(arr3D);
        }
    }

    [Fact]
    public void LookupRemappingRowMatchesReference()
    {
        var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
        WithArray1D(Base1D, texDesc, tex =>
        {
            Assert.Equal(1.75f, tex1D<float>(tex, (0.75f * 1.0f) + 0.5f));
            Assert.Equal(5.0f, tex1D<float>(tex, (0.75f * 3.0f) + 0.5f));
        });
    }

    [Fact]
    public void NormalizedReadModesAndNormalizedChannelKindsMatchReference()
    {
        byte[] u8Data = [51];
        var unormDesc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X1);
        var elemModeDesc = new cudaTextureDesc { readMode = cudaTextureReadMode.cudaReadModeElementType };
        AssertSingleTexelFloat(unormDesc, u8Data, elemModeDesc, 0x3E4CCCCDU);

        var u8Desc = cudaCreateChannelDesc<byte>();
        var normModeDesc = new cudaTextureDesc { readMode = cudaTextureReadMode.cudaReadModeNormalizedFloat };
        AssertSingleTexelFloat(u8Desc, u8Data, normModeDesc, 0x3E4CCCCDU);

        sbyte[] s8Data = [-128, 64];
        var s8Desc = cudaCreateChannelDesc<sbyte>();
        AssertPairTexelFloat(s8Desc, s8Data, normModeDesc, 0xBF800000U, 0x3F010204U);

        ushort[] u16Data = [13107];
        var u16Desc = cudaCreateChannelDesc<ushort>();
        AssertSingleTexelFloat(u16Desc, u16Data, normModeDesc, 0x3E4CCCCDU);

        short[] s16Data = [-32768, 16384];
        var s16Desc = cudaCreateChannelDesc<short>();
        AssertPairTexelFloat(s16Desc, s16Data, normModeDesc, 0xBF800000U, 0x3F000100U);

        Half[] halfData = [(Half)1.5f];
        var halfDesc = cudaCreateChannelDescHalf();
        AssertSingleTexelFloat(halfDesc, halfData, elemModeDesc, BitConverter.SingleToUInt32Bits(1.5f));
    }

    [Fact]
    public void LinearMemoryAndArrayTex1DfetchRespectBorderAndClampRule()
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        float[] data = [1.0f, 2.0f, 4.0f, 8.0f];
        fixed (float* address = data)
        {
            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeLinear };
            resDesc.res.linear.devPtr = address;
            resDesc.res.linear.desc = channelDesc;
            resDesc.res.linear.sizeInBytes = (nuint)(data.Length * sizeof(float));

            var borderDesc = new cudaTextureDesc();
            borderDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeBorder;
            borderDesc.borderColor[0] = 99.0f;
            cudaCreateTextureObject(out var borderTex, in resDesc, in borderDesc);
            try
            {
                Assert.Equal(2.0f, tex1Dfetch<float>(borderTex, 1));
                Assert.Equal(0.0f, tex1Dfetch<float>(borderTex, -1));
                Assert.Equal(0.0f, tex1Dfetch<float>(borderTex, 4));
            }
            finally
            {
                cudaDestroyTextureObject(borderTex);
            }

            var clampDesc = new cudaTextureDesc();
            clampDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
            cudaCreateTextureObject(out var clampTex, in resDesc, in clampDesc);
            try
            {
                Assert.Equal(2.0f, tex1Dfetch<float>(clampTex, 1));
                Assert.Equal(0.0f, tex1Dfetch<float>(clampTex, -5));
                Assert.Equal(0.0f, tex1Dfetch<float>(clampTex, 9));
            }
            finally
            {
                cudaDestroyTextureObject(clampTex);
            }
        }

        var arrayBorderDesc = new cudaTextureDesc();
        arrayBorderDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeBorder;
        WithArray1D(data, arrayBorderDesc, tex =>
        {
            Assert.Equal(0.0f, tex1Dfetch<float>(tex, -1));
            Assert.Equal(0.0f, tex1Dfetch<float>(tex, 4));
        });

        var arrayClampDesc = new cudaTextureDesc();
        arrayClampDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
        WithArray1D(data, arrayClampDesc, tex =>
        {
            Assert.Equal(1.0f, tex1Dfetch<float>(tex, -5));
            Assert.Equal(8.0f, tex1Dfetch<float>(tex, 9));
        });
    }

    [Fact]
    public void ReturnTypeValidationAnd32BitIntegerRuleAndIntegerBorderBits()
    {
        int[] ints = [10, 20];
        var intDesc = cudaCreateChannelDesc<int>();
        cudaMallocArray(out var intArr, in intDesc, 2);
        cudaTextureObject_t intTex = default;
        try
        {
            fixed (int* address = ints)
            {
                cudaMemcpy2DToArray(intArr, 0, 0, address, 8, 8, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = intArr;
            var texDesc = new cudaTextureDesc
            {
                readMode = cudaTextureReadMode.cudaReadModeNormalizedFloat,
            };
            texDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeBorder;
            texDesc.borderColor[0] = 1.5f;
            cudaCreateTextureObject(out intTex, in resDesc, in texDesc);

            Assert.Throws<ArgumentException>("texObj", () => tex1D<float>(intTex, 0.5f));
            Assert.Equal(10, tex1D<int>(intTex, 0.5f));
            Assert.Equal(BitConverter.SingleToInt32Bits(1.5f), tex1D<int>(intTex, 5.0f));
        }
        finally
        {
            cudaDestroyTextureObject(intTex);
            cudaFreeArray(intArr);
        }
    }

    [Fact]
    public void NaNAndInfiniteCoordinatesFollowAddressModeRules()
    {
        var clampDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModePoint };
        clampDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeClamp;
        WithArray1D(Base1D, clampDesc, tex =>
        {
            Assert.Equal(1.0f, tex1D<float>(tex, float.NaN));
            Assert.Equal(1.0f, tex1D<float>(tex, float.NegativeInfinity));
            Assert.Equal(8.0f, tex1D<float>(tex, float.PositiveInfinity));
        });

        var borderDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModePoint };
        borderDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeBorder;
        borderDesc.borderColor[0] = 7.0f;
        WithArray1D(Base1D, borderDesc, tex =>
        {
            Assert.Equal(1.0f, tex1D<float>(tex, float.NaN));
            Assert.Equal(7.0f, tex1D<float>(tex, float.NegativeInfinity));
            Assert.Equal(7.0f, tex1D<float>(tex, float.PositiveInfinity));
        });

        var wrapDesc = new cudaTextureDesc
        {
            filterMode = cudaTextureFilterMode.cudaFilterModePoint,
            normalizedCoords = 1,
        };
        wrapDesc.addressMode[0] = cudaTextureAddressMode.cudaAddressModeWrap;
        WithArray1D(Base1D, wrapDesc, tex =>
        {
            Assert.Equal(1.0f, tex1D<float>(tex, float.PositiveInfinity));
            Assert.Equal(1.0f, tex1D<float>(tex, float.NegativeInfinity));
        });
    }

    private static void WithArray1D(float[] values, cudaTextureDesc texDesc, Action<cudaTextureObject_t> action)
    {
        var channelDesc = cudaCreateChannelDesc<float>();
        cudaMallocArray(out var array, in channelDesc, (nuint)values.Length);
        cudaTextureObject_t tex = default;
        try
        {
            Copy1DFloat(array, values);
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

    private static void Copy1DFloat(cudaArray_t array, float[] values)
    {
        var bytes = (nuint)(values.Length * sizeof(float));
        fixed (float* address = values)
        {
            cudaMemcpy2DToArray(array, 0, 0, address, bytes, bytes, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
        }
    }

    private static void AssertSingleTexelFloat<TElement>(
        cudaChannelFormatDesc channelDesc,
        TElement[] values,
        cudaTextureDesc texDesc,
        uint expectedBits)
        where TElement : unmanaged
    {
        cudaMallocArray(out var array, in channelDesc, (nuint)values.Length);
        cudaTextureObject_t tex = default;
        try
        {
            var bytes = (nuint)(values.Length * sizeof(TElement));
            fixed (TElement* address = values)
            {
                cudaMemcpy2DToArray(array, 0, 0, address, bytes, bytes, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 0.5f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }

    private static void AssertPairTexelFloat<TElement>(
        cudaChannelFormatDesc channelDesc,
        TElement[] values,
        cudaTextureDesc texDesc,
        uint expected0,
        uint expected1)
        where TElement : unmanaged
    {
        cudaMallocArray(out var array, in channelDesc, (nuint)values.Length);
        cudaTextureObject_t tex = default;
        try
        {
            var bytes = (nuint)(values.Length * sizeof(TElement));
            fixed (TElement* address = values)
            {
                cudaMemcpy2DToArray(array, 0, 0, address, bytes, bytes, 1, cudaMemcpyKind.cudaMemcpyHostToDevice);
            }

            var resDesc = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resDesc.res.array.array = array;
            cudaCreateTextureObject(out tex, in resDesc, in texDesc);
            Assert.Equal(expected0, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 0.5f)));
            Assert.Equal(expected1, BitConverter.SingleToUInt32Bits(tex1D<float>(tex, 1.5f)));
        }
        finally
        {
            cudaDestroyTextureObject(tex);
            cudaFreeArray(array);
        }
    }
}
