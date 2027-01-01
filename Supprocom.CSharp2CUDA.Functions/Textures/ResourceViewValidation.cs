namespace Supprocom.CSharp2CUDA.Functions;

internal static class ResourceViewValidation
{
    // UGG override: UGG7001
    // Why: block-compressed views always expand each 2- or 4-channel 32-bit block element into a 4x4 texel block, and channels use fixed 8/16/32-bit widths.
    private const int
        BcTexelFactor = 4,
        Channels3 = 3,
        Channels4 = 4;


    /// <summary>The planes that a view makes of an array's mipmap levels; an array without mipmaps has one.</summary>
    public static TexPlane[] Resolve(TextureArrayEntry[] levels, cudaResourceViewDesc viewDesc, string paramName)
    {
        var original = levels[0];
        TextureValidation.ThrowIf(original.IsBlockCompressed || original.IsMultiPlanar,
            "Resource views are not supported on block-compressed or planar arrays.", paramName);

        ValidateRanges(original, (uint)levels.Length, viewDesc, paramName);
        var desc = original.Desc;
        var elementSize = original.ElementSize;
        var componentCount = original.ComponentCount;
        var texelsPerElement = 1;
        if (TryMapBlockCompressedFormat(viewDesc.format, out var compressed, out var requiredChannels))
        {
            ValidateBcView(original.Desc, original.Extent, viewDesc, requiredChannels, paramName);
            desc = compressed;
            elementSize = TextureValidation.GetBlockBytes(compressed.f);
            componentCount = Channels4;
            texelsPerElement = BcTexelFactor;
        }
        else
        {
            if (viewDesc.format != cudaResourceViewFormat.cudaResViewFormatNone)
            {
                desc = MapElementFormat(viewDesc.format, paramName);
                TextureValidation.ValidateChannelDesc(desc, paramName, out elementSize, out componentCount);
                TextureValidation.ThrowIf(elementSize != original.ElementSize,
                    "Resource view format element size must match the underlying array element size.", paramName);
            }

            ValidateSameExtent(original.Extent, viewDesc, paramName);
        }

        var planes = new TexPlane[viewDesc.lastMipmapLevel - viewDesc.firstMipmapLevel + 1];
        for (var i = 0; i < planes.Length; i++)
        {
            var level = levels[viewDesc.firstMipmapLevel + i];
            var slices = level.IsLayered ? viewDesc.lastLayer - viewDesc.firstLayer + 1 : level.Slices;
            planes[i] = new TexPlane(level, desc, elementSize, componentCount, texelsPerElement, viewDesc.firstLayer, slices);
        }

        return planes;
    }

    private static void ValidateRanges(TextureArrayEntry original, uint levelCount, cudaResourceViewDesc viewDesc, string paramName)
    {
        TextureValidation.ThrowIf(
            viewDesc.firstMipmapLevel > viewDesc.lastMipmapLevel || viewDesc.lastMipmapLevel >= levelCount,
            "Resource view mipmap level range is out of bounds.", paramName);

        if (!original.IsLayered)
        {
            TextureValidation.ThrowIf(viewDesc.firstLayer != 0 || viewDesc.lastLayer != 0,
                "Layer range must be zero for non-layered resources.", paramName);
        }
        else if (viewDesc.firstLayer > viewDesc.lastLayer || viewDesc.lastLayer >= original.Slices)
        {
            throw new ArgumentException("Resource view layer range is out of bounds.", paramName);
        }

        // A layered cubemap's layers are its faces; sampling needs whole cubes.
        TextureValidation.ThrowIf(
            original.IsCubemapLayered
                && (viewDesc.firstLayer % TextureValidation.CubemapFaces != 0 || (viewDesc.lastLayer + 1) % TextureValidation.CubemapFaces != 0),
            "The layer range of a layered cubemap must start and end with a whole cube.", paramName);
    }

    private static void ValidateSameExtent(cudaExtent baseExtent, cudaResourceViewDesc viewDesc, string paramName)
    {
        TextureValidation.ThrowIf(viewDesc.width != baseExtent.width || viewDesc.height != baseExtent.height || viewDesc.depth != baseExtent.depth,
            "Resource view dimensions must match the underlying array dimensions.", paramName);
    }

    private static void ValidateBcView(
        cudaChannelFormatDesc baseDesc,
        cudaExtent baseExtent,
        cudaResourceViewDesc viewDesc,
        int requiredChannels,
        string paramName)
    {
        var isUint2 = baseDesc is { f: cudaChannelFormatKind.cudaChannelFormatKindUnsigned, x: TextureValidation.ChannelBits32, y: TextureValidation.ChannelBits32, z: 0, w: 0 };
        var isUint4 = baseDesc is { f: cudaChannelFormatKind.cudaChannelFormatKindUnsigned, x: TextureValidation.ChannelBits32, y: TextureValidation.ChannelBits32, z: TextureValidation.ChannelBits32, w: TextureValidation.ChannelBits32 };
        // UGG override: UGG7001
        // Why: 64-bit BC1/BC4 blocks map to 2-channel uint2 arrays and 128-bit BC blocks map to 4-channel uint4 arrays.
        TextureValidation.ThrowIf((requiredChannels == 2 && !isUint2) || (requiredChannels == Channels4 && !isUint4),
            "Block-compressed resource view requires a matching unsigned 32-bit 2- or 4-channel array.", paramName);

        TextureValidation.ThrowIf(
            baseExtent.height == 0
                || baseExtent.width > nuint.MaxValue / BcTexelFactor
                || baseExtent.height > nuint.MaxValue / BcTexelFactor
                || viewDesc.width != baseExtent.width * BcTexelFactor
                || viewDesc.height != baseExtent.height * BcTexelFactor
                || viewDesc.depth != baseExtent.depth,
            "Block-compressed resource view width and height must be 4 times the underlying array dimensions.", paramName);
    }

    private static bool TryMapBlockCompressedFormat(
        cudaResourceViewFormat format,
        out cudaChannelFormatDesc desc,
        out int requiredChannels)
    {
        (desc, requiredChannels) = format switch
        {
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed1 =>
                (MakeDesc(TextureValidation.ChannelBits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1), 2),
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed2 =>
                (MakeDesc(TextureValidation.ChannelBits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2), Channels4),
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed3 =>
                (MakeDesc(TextureValidation.ChannelBits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3), Channels4),
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed4 =>
                (MakeDesc(TextureValidation.ChannelBits8, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4), 2),
            cudaResourceViewFormat.cudaResViewFormatSignedBlockCompressed4 =>
                (MakeDesc(TextureValidation.ChannelBits8, 1, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4), 2),
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed5 =>
                (MakeDesc(TextureValidation.ChannelBits8, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5), Channels4),
            cudaResourceViewFormat.cudaResViewFormatSignedBlockCompressed5 =>
                (MakeDesc(TextureValidation.ChannelBits8, 2, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed5), Channels4),
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed6H =>
                (MakeDesc(TextureValidation.ChannelBits16, Channels3, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H), Channels4),
            cudaResourceViewFormat.cudaResViewFormatSignedBlockCompressed6H =>
                (MakeDesc(TextureValidation.ChannelBits16, Channels3, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H), Channels4),
            cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed7 =>
                (MakeDesc(TextureValidation.ChannelBits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7), Channels4),
            _ => (default(cudaChannelFormatDesc), 0),
        };
        return requiredChannels != 0;
    }

    private static cudaChannelFormatDesc MapElementFormat(cudaResourceViewFormat format, string paramName) => format switch
    {
        cudaResourceViewFormat.cudaResViewFormatUnsignedChar1 => MakeDesc(TextureValidation.ChannelBits8, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedChar2 => MakeDesc(TextureValidation.ChannelBits8, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedChar4 => MakeDesc(TextureValidation.ChannelBits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatSignedChar1 => MakeDesc(TextureValidation.ChannelBits8, 1, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedChar2 => MakeDesc(TextureValidation.ChannelBits8, 2, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedChar4 => MakeDesc(TextureValidation.ChannelBits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedShort1 => MakeDesc(TextureValidation.ChannelBits16, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedShort2 => MakeDesc(TextureValidation.ChannelBits16, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedShort4 => MakeDesc(TextureValidation.ChannelBits16, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatSignedShort1 => MakeDesc(TextureValidation.ChannelBits16, 1, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedShort2 => MakeDesc(TextureValidation.ChannelBits16, 2, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedShort4 => MakeDesc(TextureValidation.ChannelBits16, Channels4, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedInt1 => MakeDesc(TextureValidation.ChannelBits32, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedInt2 => MakeDesc(TextureValidation.ChannelBits32, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedInt4 => MakeDesc(TextureValidation.ChannelBits32, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatSignedInt1 => MakeDesc(TextureValidation.ChannelBits32, 1, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedInt2 => MakeDesc(TextureValidation.ChannelBits32, 2, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedInt4 => MakeDesc(TextureValidation.ChannelBits32, Channels4, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatHalf1 => MakeDesc(TextureValidation.ChannelBits16, 1, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatHalf2 => MakeDesc(TextureValidation.ChannelBits16, 2, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatHalf4 => MakeDesc(TextureValidation.ChannelBits16, Channels4, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatFloat1 => MakeDesc(TextureValidation.ChannelBits32, 1, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatFloat2 => MakeDesc(TextureValidation.ChannelBits32, 2, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatFloat4 => MakeDesc(TextureValidation.ChannelBits32, Channels4, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        _ => throw new ArgumentException("Invalid resource view format.", paramName),
    };

    // UGG override: UGG7001
    // Why: x is always set; y, z and w only when the format has a second, third or fourth channel.
    private static cudaChannelFormatDesc MakeDesc(int bits, int channels, cudaChannelFormatKind kind) =>
        new()
        {
            x = bits,
            y = channels >= 2 ? bits : 0,
            z = channels >= Channels3 ? bits : 0,
            w = channels >= Channels4 ? bits : 0,
            f = kind,
        };
}
