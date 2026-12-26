using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class TextureFormatTests
{
    [Fact]
    public void Bc1RowsMatchBcref()
    {
        ReadOnlySpan<byte> fourColor = [0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4];
        AssertFloat4(0x3F800000u, 0u, 0u, 0x3F800000u, BlockCompression.DecodeBlock(fourColor, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1, 0, 0, false));
        AssertFloat4(0u, 0u, 0x3F800000u, 0x3F800000u, BlockCompression.DecodeBlock(fourColor, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1, 1, 0, false));
        AssertFloat4(0x3F2AAAABu, 0u, 0x3EAAAAABu, 0x3F800000u, BlockCompression.DecodeBlock(fourColor, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1, 2, 0, false));
        AssertFloat4(0x3EAAAAABu, 0u, 0x3F2AAAABu, 0x3F800000u, BlockCompression.DecodeBlock(fourColor, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1, 3, 0, false));

        ReadOnlySpan<byte> threeColor = [0x1F, 0x00, 0x00, 0xF8, 0xE4, 0xE4, 0xE4, 0xE4];
        AssertFloat4(0x3F000000u, 0u, 0x3F000000u, 0x3F800000u, BlockCompression.DecodeBlock(threeColor, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1, 2, 0, false));
        AssertFloat4(0u, 0u, 0u, 0u, BlockCompression.DecodeBlock(threeColor, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1, 3, 0, false));
    }

    [Fact]
    public void Bc2AndBc3RowsMatchKhronosDfs131()
    {
        ReadOnlySpan<byte> bc2 = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0x1F, 0x00, 0x00, 0xF8, 0xE4, 0xE4, 0xE4, 0xE4];
        AssertFloat4(0x00000000u, 0u, 0x3F800000u, 0x00000000u, BlockCompression.DecodeBlock(bc2, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2, 0, 0, false));
        AssertFloat4(0x3F800000u, 0u, 0x00000000u, 0x3D888889u, BlockCompression.DecodeBlock(bc2, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2, 1, 0, false));
        AssertFloat4(0x3EAAAAABu, 0u, 0x3F2AAAABu, 0x3E088889u, BlockCompression.DecodeBlock(bc2, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2, 2, 0, false));
        AssertFloat4(0x3DBA0B38u, 0u, 0x3ECDD008u, 0x3E088889u, BlockCompression.DecodeBlock(bc2, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2SRGB, 2, 0, false));
        AssertFloat4(0x3F2AAAABu, 0u, 0x3EAAAAABu, 0x3F800000u, BlockCompression.DecodeBlock(bc2, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2, 3, 3, false));

        ReadOnlySpan<byte> bc3 = [0xFF, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA, 0x1F, 0x00, 0x00, 0xF8, 0xE4, 0xE4, 0xE4, 0xE4];
        AssertFloat4(0x3EAAAAABu, 0u, 0x3F2AAAABu, 0x3F5B6DB7u, BlockCompression.DecodeBlock(bc3, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 2, 0, false));
        AssertFloat4(0x3DBA0B38u, 0u, 0x3ECDD008u, 0x3F5B6DB7u, BlockCompression.DecodeBlock(bc3, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 2, 0, true));
        AssertFloat4(0x3F2AAAABu, 0u, 0x3EAAAAABu, 0x3F36DB6Eu, BlockCompression.DecodeBlock(bc3, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 3, 0, false));
        AssertFloat4(0x3F800000u, 0u, 0x00000000u, 0x3EDB6DB7u, BlockCompression.DecodeBlock(bc3, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 1, 1, false));

        ReadOnlySpan<byte> bc3b = [0x00, 0xFF, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA, 0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4];
        AssertFloat4(0x3F2AAAABu, 0u, 0x3EAAAAABu, 0x3E4CCCCDu, BlockCompression.DecodeBlock(bc3b, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 2, 0, false));
        AssertFloat4(0x3F2AAAABu, 0u, 0x3EAAAAABu, 0x00000000u, BlockCompression.DecodeBlock(bc3b, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 2, 1, false));
        AssertFloat4(0x3EAAAAABu, 0u, 0x3F2AAAABu, 0x3F800000u, BlockCompression.DecodeBlock(bc3b, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3, 3, 1, false));
    }

    [Fact]
    public void Bc4AndBc5RowsMatchBcrefIncludingSignedMinus127VsMinus128()
    {
        ReadOnlySpan<byte> bc4Hi = [0xFF, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        Assert.Equal(0x3F5B6DB7u, Bits(BlockCompression.DecodeBlock(bc4Hi, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4, 2, 0, false).x));
        Assert.Equal(0x3F36DB6Eu, Bits(BlockCompression.DecodeBlock(bc4Hi, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4, 3, 0, false).x));
        Assert.Equal(0x3EDB6DB7u, Bits(BlockCompression.DecodeBlock(bc4Hi, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4, 1, 1, false).x));

        ReadOnlySpan<byte> bc4Lo = [0x00, 0xFF, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        Assert.Equal(0x3E4CCCCDu, Bits(BlockCompression.DecodeBlock(bc4Lo, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4, 2, 0, false).x));
        Assert.Equal(0x00000000u, Bits(BlockCompression.DecodeBlock(bc4Lo, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4, 2, 1, false).x));
        Assert.Equal(0x3F800000u, Bits(BlockCompression.DecodeBlock(bc4Lo, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4, 3, 1, false).x));

        ReadOnlySpan<byte> bc4Signed = [0x7F, 0x80, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        Assert.Equal(0xBF800000u, Bits(BlockCompression.DecodeBlock(bc4Signed, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4, 1, 0, false).x));
        Assert.Equal(0x3F36DB6Eu, Bits(BlockCompression.DecodeBlock(bc4Signed, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4, 2, 0, false).x));

        // -127 vs -128: after clamping -128 -> -127, r0 == r1 so 6-value rule applies (code 6 -> -1, code 7 -> +1).
        ReadOnlySpan<byte> bc4Edge = [0x81, 0x80, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        Assert.Equal(0xBF800000u, Bits(BlockCompression.DecodeBlock(bc4Edge, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4, 2, 1, false).x));
        Assert.Equal(0x3F800000u, Bits(BlockCompression.DecodeBlock(bc4Edge, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4, 3, 1, false).x));

        ReadOnlySpan<byte> bc5 = [0xFF, 0x00, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA, 0x00, 0xFF, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        var v = BlockCompression.DecodeBlock(bc5, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5, 2, 0, true);
        AssertFloat4(0x3F5B6DB7u, 0x3E4CCCCDu, 0u, 0x3F800000u, v);
    }

    [Theory]
    [MemberData(nameof(Bc7Vectors))]
    public void Bc7AllModesMatchIndependentPythonReference(byte[] block, int x, int y, uint[] lin, uint[] srgb)
    {
        ArgumentNullException.ThrowIfNull(lin);
        ArgumentNullException.ThrowIfNull(srgb);
        AssertFloat4(lin[0], lin[1], lin[2], lin[3], BlockCompression.DecodeBlock(block, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7, x, y, false));
        AssertFloat4(srgb[0], srgb[1], srgb[2], srgb[3], BlockCompression.DecodeBlock(block, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB, x, y, false));
        AssertFloat4(srgb[0], srgb[1], srgb[2], srgb[3], BlockCompression.DecodeBlock(block, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7, x, y, true));
    }

    [Fact]
    public void Bc7ReservedLowByteZeroReturnsZero()
    {
        ReadOnlySpan<byte> reserved = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        AssertFloat4(0u, 0u, 0u, 0u, BlockCompression.DecodeBlock(reserved, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7, 0, 0, false));
    }

    [Theory]
    [MemberData(nameof(Bc6hVectors))]
    public void Bc6hAll14ModesMatchIndependentPythonReference(byte[] block, int x, int y, uint[] u, uint[] s)
    {
        ArgumentNullException.ThrowIfNull(u);
        ArgumentNullException.ThrowIfNull(s);
        AssertFloat4(u[0], u[1], u[2], u[3], BlockCompression.DecodeBlock(block, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H, x, y, false));
        AssertFloat4(s[0], s[1], s[2], s[3], BlockCompression.DecodeBlock(block, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H, x, y, false));
    }

    [Fact]
    public void Bc6hReservedModesAndSignedNegInfMatchDfs131()
    {
        ReadOnlySpan<byte> modes = [19, 23, 27, 31];
        foreach (ref readonly var mode in modes)
        {
            ReadOnlySpan<byte> blk = [mode, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            AssertFloat4(0u, 0u, 0u, 0x3F800000u, BlockCompression.DecodeBlock(blk, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H, 1, 1, false));
        }

        ReadOnlySpan<byte> negInf = [0x0F, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        AssertFloat4(0xFF800000u, 0u, 0u, 0x3F800000u, BlockCompression.DecodeBlock(negInf, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H, 0, 0, false));
    }

    [Fact]
    public void Packed1010102AndPacked444AndSrgbTable()
    {
        AssertFloat4(0x3F800000u, 0u, 0u, 0x3EAAAAABu, BlockCompression.DecodePacked1010102(0x400003FFu));
        var p444 = BlockCompression.DecodePacked444(0x04030201u);
        Assert.Equal((byte)1, p444.x);
        Assert.Equal((byte)2, p444.y);
        Assert.Equal((byte)3, p444.z);
        Assert.Equal((byte)4, p444.w);

        Assert.Equal(256, BlockCompressionTables.SrgbTableBits.Length);
        Assert.Equal(0x00000000u, BlockCompressionTables.SrgbTableBits[0]);
        Assert.Equal(0x3B46EB61u, BlockCompressionTables.SrgbTableBits[10]);
        Assert.Equal(0x3B5B518Eu, BlockCompressionTables.SrgbTableBits[11]);
        Assert.Equal(0x3E5D0A89u, BlockCompressionTables.SrgbTableBits[128]);
        Assert.Equal(0x3F00BD2Bu, BlockCompressionTables.SrgbTableBits[188]);
        Assert.Equal(0x3F800000u, BlockCompressionTables.SrgbTableBits[255]);
    }

    [Fact]
    public unsafe void Nv12AndPlanarParentCopyAndPacked422AndBcSurfaceRules()
    {
        var nv12Desc = cudaCreateChannelDescNV12();
        Assert.Equal(new cudaChannelFormatDesc { x = 8, y = 8, z = 8, w = 0, f = cudaChannelFormatKind.cudaChannelFormatKindNV12 }, nv12Desc);

        cudaMallocArray(out var nv12, in nv12Desc, 4, 2, cudaArraySurfaceLoadStore);
        var planarDesc = cudaCreateChannelDesc(8, 8, 8, 0, cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Planar420);
        cudaMallocArray(out var planar, in planarDesc, 4, 2);
        var packed422Desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed422);
        cudaMallocArray(out var packed422, in packed422Desc, 4, 2, cudaArraySurfaceLoadStore);
        var bc1Desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1);
        cudaMallocArray(out var bc1, in bc1Desc, 4, 4, cudaArraySurfaceLoadStore);
        try
        {
            var bytes = Enumerable.Range(0, 12).Select(static i => (byte)i).ToArray();
            fixed (byte* p = bytes)
            {
                cudaMemcpy2DToArray(nv12, 0, 0, p, 4, 4, 3, cudaMemcpyKind.cudaMemcpyHostToDevice);
                var address = (nint)p;
                Assert.Throws<ArgumentException>("dst", () => cudaMemcpy2DToArray(planar, 0, 0, (void*)address, 4, 4, 2, cudaMemcpyKind.cudaMemcpyHostToDevice));
            }
            cudaArrayGetPlane(out var plane1, nv12, 1);
            var resPlane1 = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resPlane1.res.array.array = plane1;
            cudaCreateSurfaceObject(out var surfPlane1, in resPlane1);
            try { var uv = surf2Dread<uchar2>(surfPlane1, 2, 0); Assert.Equal((byte)10, uv.x); Assert.Equal((byte)11, uv.y); }
            finally { cudaDestroySurfaceObject(surfPlane1); }
            Assert.Throws<ArgumentException>("planeIdx", () => cudaArrayGetPlane(out _, nv12, 2));
            Assert.Throws<ArgumentException>("planeIdx", () => cudaArrayGetPlane(out _, bc1, 0));
            AssertNv12Packed422AndBcRules(nv12, packed422, bc1);
        }
        finally
        {
            cudaFreeArray(bc1);
            cudaFreeArray(packed422);
            cudaFreeArray(planar);
            cudaFreeArray(nv12);
        }
    }

    private static unsafe void AssertNv12Packed422AndBcRules(cudaArray_t nv12, cudaArray_t packed422, cudaArray_t bc1)
    {
        var texDesc = new cudaTextureDesc();
        var resNv12 = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        resNv12.res.array.array = nv12;
        Assert.Throws<NotSupportedException>(() => cudaCreateTextureObject(out _, in resNv12, in texDesc));
        Assert.Throws<NotSupportedException>(() => cudaCreateSurfaceObject(out _, in resNv12));
        var res422 = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        res422.res.array.array = packed422;
        Assert.Throws<NotSupportedException>(() => cudaCreateTextureObject(out _, in res422, in texDesc));
        Assert.Throws<NotSupportedException>(() => cudaCreateSurfaceObject(out _, in res422));
        var resBc1 = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        resBc1.res.array.array = bc1;
        Assert.Throws<ArgumentException>("pResDesc", () => cudaCreateSurfaceObject(out _, in resBc1));
    }

    [Fact]
    public unsafe void ResourceViewValidationAndSnapshots()
    {
        var uint2Desc = cudaCreateChannelDesc<uint2>();
        cudaMallocArray(out var arrUint2, in uint2Desc, 1, 1);
        var uintDesc = cudaCreateChannelDesc<uint>();
        cudaMallocArray(out var arrUint, in uintDesc, 2, 1);
        var layeredDesc = cudaCreateChannelDesc<float>();
        cudaMalloc3DArray(out var arrLayered, in layeredDesc, make_cudaExtent(2, 2, 3), cudaArrayLayered);
        try
        {
            var resU2 = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
            resU2.res.array.array = arrUint2;
            var bcView = new cudaResourceViewDesc { format = cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed1, width = 4, height = 4 };
            var texDesc = new cudaTextureDesc { filterMode = cudaTextureFilterMode.cudaFilterModeLinear };
            cudaCreateTextureObject(out var texBc, in resU2, in texDesc, &bcView);
            try
            {
                cudaGetTextureObjectResourceViewDesc(out var storedView, texBc);
                Assert.Equal(bcView, storedView);
                var entry = TextureRegistry.GetTextureObject(texBc.Handle);
                Assert.True(entry.IsBlockCompressedView);
                Assert.Equal((nuint)4, entry.ViewWidth);
                Assert.Equal((nuint)4, entry.ViewHeight);
            }
            finally
            {
                cudaDestroyTextureObject(texBc);
            }

            var badBcView = new cudaResourceViewDesc { format = cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed1, width = 1, height = 1 };
            var badBcViewAddr = (nint)(&badBcView);
            Assert.Throws<ArgumentException>("pResViewDesc", () => cudaCreateTextureObject(out _, in resU2, in texDesc, (void*)badBcViewAddr));
            AssertFloatAndLayerViews(arrUint, arrLayered, texDesc);
        }
        finally
        {
            cudaFreeArray(arrLayered);
            cudaFreeArray(arrUint);
            cudaFreeArray(arrUint2);
        }
    }

    private static unsafe void AssertFloatAndLayerViews(cudaArray_t arrUint, cudaArray_t arrLayered, cudaTextureDesc texDesc)
    {
        var resU1 = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        resU1.res.array.array = arrUint;
        var floatView = new cudaResourceViewDesc { format = cudaResourceViewFormat.cudaResViewFormatFloat1, width = 2, height = 1 };
        cudaCreateTextureObject(out var texFloat, in resU1, in texDesc, &floatView);
        try { Assert.Equal(cudaChannelFormatKind.cudaChannelFormatKindFloat, TextureRegistry.GetTextureObject(texFloat.Handle).ChannelDesc.f); }
        finally { cudaDestroyTextureObject(texFloat); }

        var resLayer = new cudaResourceDesc { resType = cudaResourceType.cudaResourceTypeArray };
        resLayer.res.array.array = arrLayered;
        var layerView = new cudaResourceViewDesc { format = cudaResourceViewFormat.cudaResViewFormatNone, width = 2, height = 2, depth = 3, firstLayer = 1, lastLayer = 2 };
        cudaCreateTextureObject(out var texLayer, in resLayer, in texDesc, &layerView);
        try
        {
            var entry = TextureRegistry.GetTextureObject(texLayer.Handle);
            Assert.Equal(1u, entry.FirstLayer);
            Assert.Equal(2u, entry.LastLayer);
        }
        finally { cudaDestroyTextureObject(texLayer); }
    }

    public static TheoryData<byte[], int, int, uint[], uint[]> Bc7Vectors => new()
    {
        { [0x2B, 0x62, 0xFB, 0x62, 0xAE, 0x67, 0x11, 0xA4, 0x99, 0xD7, 0x7C, 0xAC, 0x49, 0x99, 0x02, 0xE7], 0, 0, [0x3D989899u, 0x3EA0A0A1u, 0x3D888889u, 0x3F800000u], [0x3BD56360u, 0x3DA44A4Au, 0x3BB7AD6Fu, 0x3F800000u] },
        { [0x2B, 0x62, 0xFB, 0x62, 0xAE, 0x67, 0x11, 0xA4, 0x99, 0xD7, 0x7C, 0xAC, 0x49, 0x99, 0x02, 0xE7], 1, 2, [0x3D888889u, 0x3E6CECEDu, 0x3CC0C0C1u, 0x3F800000u], [0x3BB7AD6Fu, 0x3D332381u, 0x3AEEB40Eu, 0x3F800000u] },
        { [0x46, 0x52, 0xEB, 0x7C, 0xD7, 0x41, 0x7E, 0xCD, 0x23, 0x2E, 0x00, 0x68, 0x31, 0x63, 0x08, 0x52], 1, 2, [0x3F078788u, 0x3E5CDCDDu, 0x3E64E4E5u, 0x3F800000u], [0x3E78188Bu, 0x3D1C7C30u, 0x3D2796B2u, 0x3F800000u] },
        { [0x34, 0x06, 0x16, 0xE1, 0xF2, 0x72, 0xFA, 0xD6, 0x6E, 0xC8, 0x45, 0x67, 0xBF, 0x81, 0x90, 0xF9], 1, 2, [0x3D30B0B1u, 0x3F64E4E5u, 0x3F0C8C8Du, 0x3F800000u], [0x3B5B518Eu, 0x3F469C49u, 0x3E8645B8u, 0x3F800000u] },
        { [0x18, 0xD2, 0x89, 0xF5, 0xD1, 0x25, 0x6E, 0x7E, 0xB7, 0x4F, 0x11, 0x29, 0x2A, 0xB0, 0xFD, 0xEE], 3, 3, [0x3F35B5B6u, 0x3F52D2D3u, 0x3E9A9A9Bu, 0x3F800000u], [0x3EEC955Bu, 0x3F24FC9Fu, 0x3D97FD49u, 0x3F800000u] },
        { [0x30, 0xE5, 0x21, 0x72, 0xCD, 0x79, 0xBB, 0xB2, 0xB3, 0x64, 0xC1, 0x36, 0x1F, 0x4A, 0x23, 0x4B], 1, 2, [0x3F27A7A8u, 0x3E30B0B1u, 0x3EBEBEBFu, 0x3EC0C0C1u], [0x3EC5DA14u, 0x3CCE54ACu, 0x3DEA5D18u, 0x3EC0C0C1u] },
        { [0xD0, 0x53, 0x95, 0xF1, 0xBD, 0x6E, 0xF5, 0x80, 0x2A, 0x21, 0x5A, 0x74, 0xA6, 0x23, 0xDA, 0xAF], 3, 3, [0x3ECECECFu, 0x3F6BEBECu, 0x3F79F9FAu, 0x3DE8E8E9u], [0x3E0AE377u, 0x3F54AD56u, 0x3F7282AEu, 0x3DE8E8E9u] },
        { [0xE0, 0xD6, 0x0D, 0xD7, 0x7C, 0xD9, 0xA2, 0xFF, 0x3B, 0xB4, 0x1B, 0x9B, 0xB6, 0xEE, 0x5C, 0x3B], 1, 2, [0x3E58D8D9u, 0x3F4DCDCEu, 0x3F800000u, 0x3F37B7B8u], [0x3D171964u, 0x3F1C4970u, 0x3F800000u, 0x3F37B7B8u] },
        { [0xC0, 0xA3, 0xE1, 0x89, 0xB8, 0x44, 0x52, 0x07, 0xC1, 0x18, 0x28, 0xF0, 0x74, 0x13, 0x59, 0x3D], 3, 3, [0x3EE8E8E9u, 0x3F018182u, 0x3E30B0B1u, 0x3E888889u], [0x3E32D6C5u, 0x3E60CB7Au, 0x3CCE54ACu, 0x3E888889u] },
        { [0x80, 0x2F, 0x8E, 0x23, 0x5D, 0xA3, 0x9E, 0xBB, 0xF0, 0xE7, 0xF8, 0x4C, 0x44, 0xE6, 0x55, 0x9F], 1, 2, [0x3E20A0A1u, 0x3EBCBCBDu, 0x3F2AAAABu, 0x3EC2C2C3u], [0x3CADD37Du, 0x3DE53CD4u, 0x3ECDD008u, 0x3EC2C2C3u] },
    };

    public static TheoryData<byte[], int, int, uint[], uint[]> Bc6hVectors => new()
    {
        { [0xC0, 0xF2, 0x78, 0xA5, 0xB7, 0x2D, 0x04, 0x7B, 0x56, 0x43, 0xB2, 0x54, 0xC6, 0x41, 0xD0, 0xE2], 3, 3, [0x45C06000u, 0x436BA000u, 0x46A8E000u, 0x3F800000u], [0xBB86E000u, 0xC0306000u, 0xB9B5E000u, 0x3F800000u] },
        { [0x61, 0x4D, 0x25, 0xD6, 0x68, 0x55, 0x87, 0x64, 0xC0, 0xD2, 0x9C, 0x96, 0x32, 0xCA, 0x9F, 0xF6], 1, 2, [0x417E0000u, 0x41884000u, 0x45FCE000u, 0x3F800000u], [0xC441C000u, 0xC42D6000u, 0xBB440000u, 0x3F800000u] },
        { [0x02, 0xA8, 0xD2, 0x07, 0x19, 0x7D, 0x0A, 0x4D, 0x2A, 0x62, 0x87, 0xD7, 0x9D, 0x53, 0x6E, 0x09], 1, 2, [0x421FC000u, 0x46CE6000u, 0x40C18000u, 0x3F800000u], [0xC2C42000u, 0xB9670000u, 0xC580A000u, 0x3F800000u] },
        { [0xA3, 0x03, 0x7F, 0x38, 0xC9, 0xA5, 0x8D, 0x36, 0x94, 0xF1, 0x71, 0x19, 0x08, 0xDC, 0x3D, 0x1D], 1, 2, [0x38648000u, 0x3BDA2000u, 0x3A5E6000u, 0x3F800000u], [0x38E4A000u, 0x3FB46000u, 0x3CBCE000u, 0x3F800000u] },
        { [0x86, 0x14, 0x86, 0xCA, 0xDC, 0x1D, 0x16, 0xF1, 0xD2, 0xA0, 0x30, 0xDD, 0x49, 0x77, 0xAA, 0x58], 1, 2, [0x4100A000u, 0x41AD0000u, 0x3CB04000u, 0x3F800000u], [0xC5028000u, 0xC3A9A000u, 0x41608000u, 0x3F800000u] },
        { [0x27, 0x6F, 0x33, 0xFB, 0x8C, 0x45, 0x99, 0xDA, 0x3C, 0x30, 0x1A, 0x1F, 0xB4, 0x00, 0x79, 0x6C], 1, 2, [0x3FB74000u, 0x3DC60000u, 0x3C686000u, 0x3F800000u], [0xBF584000u, 0x438C0000u, 0x40D0E000u, 0x3F800000u] },
        { [0x0A, 0x81, 0x3A, 0x8D, 0x9E, 0xBD, 0x22, 0x95, 0x7A, 0xDF, 0xD9, 0xE3, 0xF5, 0x9B, 0xE5, 0xA6], 1, 2, [0x3FCAE000u, 0x44816000u, 0x46040000u, 0x3F800000u], [0xC76DE000u, 0xBE010000u, 0xBAFBA000u, 0x3F800000u] },
        { [0xAB, 0xDC, 0xE7, 0xBD, 0x4F, 0xE5, 0xA4, 0x7F, 0xE4, 0x6E, 0xC3, 0x25, 0x60, 0x24, 0xB4, 0xBA], 1, 2, [0x3AAC0000u, 0x43806000u, 0x3BBF2000u, 0x3F800000u], [0x3D582000u, 0xC0012000u, 0x3F7E4000u, 0x3F800000u] },
        { [0x6E, 0xED, 0xEE, 0x50, 0x61, 0x5D, 0x2D, 0x3A, 0x22, 0x1D, 0x82, 0xE9, 0xA2, 0xBF, 0x21, 0xF5], 1, 2, [0x42AA4000u, 0x468F6000u, 0x3CFAA000u, 0x3F800000u], [0xC1BAE000u, 0xB9F0A000u, 0x41F54000u, 0x3F800000u] },
        { [0x0F, 0x48, 0x9B, 0x80, 0x12, 0x85, 0xB0, 0x23, 0x8C, 0xAD, 0x6D, 0x2B, 0x0D, 0x48, 0xF0, 0x08], 1, 2, [0x3CFAE000u, 0x3986C000u, 0x3A036000u, 0x3F800000u], [0x41F5C000u, 0x3B0D8000u, 0x3C06C000u, 0x3F800000u] },
        { [0xF2, 0x5A, 0xA2, 0x13, 0x24, 0xFD, 0x39, 0xDE, 0xCA, 0x5C, 0x2C, 0xEF, 0x4E, 0xE3, 0x5C, 0x43], 1, 2, [0x44742000u, 0x3C7EA000u, 0x477FE000u, 0x3F800000u], [0xBE36A000u, 0x40FD4000u, 0xB7BA0000u, 0x3F800000u] },
        { [0x76, 0xC6, 0x56, 0xD6, 0xE6, 0x9D, 0x45, 0x82, 0x72, 0x9A, 0xD5, 0xF5, 0xFA, 0x07, 0x98, 0x92], 1, 2, [0x3AB1C000u, 0x435A4000u, 0x3DC84000u, 0x3F800000u], [0x3D638000u, 0xC06A8000u, 0x43908000u, 0x3F800000u] },
        { [0xFA, 0x33, 0x0A, 0x99, 0xA9, 0x3D, 0x51, 0x26, 0x1A, 0xD8, 0x7E, 0xFB, 0xA6, 0x2B, 0xD3, 0xE0], 1, 2, [0x412DA000u, 0x39A20000u, 0x44E76000u, 0x3F800000u], [0xC4C38000u, 0x3B440000u, 0xBD502000u, 0x3F800000u] },
        { [0x7E, 0x9F, 0xBE, 0x5C, 0x6C, 0xDD, 0x5D, 0xCA, 0xC3, 0x17, 0x27, 0x01, 0x53, 0x50, 0x0F, 0x2F], 1, 2, [0x4574E000u, 0x45DF6000u, 0x417DA000u, 0x3F800000u], [0xBC924000u, 0xBBBD2000u, 0xBBA5E000u, 0x3F800000u] },
    };

    private static uint Bits(float v) => BitConverter.SingleToUInt32Bits(v);

    private static void AssertFloat4(uint r, uint g, uint b, uint a, float4 actual)
    {
        Assert.Equal(r, Bits(actual.x));
        Assert.Equal(g, Bits(actual.y));
        Assert.Equal(b, Bits(actual.z));
        Assert.Equal(a, Bits(actual.w));
    }
}
