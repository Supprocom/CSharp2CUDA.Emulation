using System.Diagnostics;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class ResourceViewValidation
{
    // UGG override: UGG7001
    // Why: block-compressed views always expand each 2- or 4-channel 32-bit block element into a 4x4 texel block, and channels use fixed 8/16/32-bit widths.
    private const int
        BcTexelFactor = 4,
        Channels4 = 4,
        Bits8 = 8,
        Bits16 = 16,
        Bits32 = 32;

    public static void ValidateAndResolve(
        cudaResourceType resType,
        TextureArrayEntry? arrayEntry,
        MipmappedArrayEntry? mipmappedEntry,
        cudaResourceViewDesc viewDesc,
        string paramName,
        out cudaChannelFormatDesc effectiveDesc,
        out nuint effectiveElementSize,
        out int effectiveComponentCount,
        out bool isBlockCompressedView)
    {
        if (resType is not (cudaResourceType.cudaResourceTypeArray or cudaResourceType.cudaResourceTypeMipmappedArray))
        {
            throw new ArgumentException("Resource view descriptors require an array or mipmapped array resource.", paramName);
        }

        GetResourceMetadata(
            arrayEntry,
            mipmappedEntry,
            out var baseDesc,
            out var baseElementSize,
            out var baseComponentCount,
            out var flags,
            out var levelCount,
            out var topExtent);

        if (TextureValidation.IsBlockCompressed(baseDesc.f) || TextureValidation.IsMultiPlanar(baseDesc.f))
        {
            throw new ArgumentException("Resource views are not supported on block-compressed or planar arrays.", paramName);
        }

        ValidateRanges(topExtent, flags, levelCount, viewDesc, paramName);
        var baseExtent = mipmappedEntry is not null
            ? mipmappedEntry.LevelEntries[viewDesc.firstMipmapLevel].Extent
            : topExtent;

        if (viewDesc.format == cudaResourceViewFormat.cudaResViewFormatNone)
        {
            ValidateSameExtent(baseExtent, viewDesc, paramName);
            effectiveDesc = baseDesc;
            effectiveElementSize = baseElementSize;
            effectiveComponentCount = baseComponentCount;
            isBlockCompressedView = false;
            return;
        }

        if (TryMapBlockCompressedFormat(viewDesc.format, out effectiveDesc, out var requiredChannels))
        {
            ValidateBcView(baseDesc, baseExtent, viewDesc, requiredChannels, paramName);
            effectiveElementSize = TextureValidation.GetBlockBytes(effectiveDesc.f);
            effectiveComponentCount = Channels4;
            isBlockCompressedView = true;
            return;
        }

        effectiveDesc = MapElementFormat(viewDesc.format, paramName);
        TextureValidation.ValidateChannelDesc(effectiveDesc, paramName, out effectiveElementSize, out effectiveComponentCount);
        if (effectiveElementSize != baseElementSize)
        {
            throw new ArgumentException("Resource view format element size must match the underlying array element size.", paramName);
        }

        ValidateSameExtent(baseExtent, viewDesc, paramName);
        isBlockCompressedView = false;
    }

    private static void GetResourceMetadata(
        TextureArrayEntry? arrayEntry,
        MipmappedArrayEntry? mipmappedEntry,
        out cudaChannelFormatDesc desc,
        out nuint elementSize,
        out int componentCount,
        out uint flags,
        out uint levelCount,
        out cudaExtent extent)
    {
        if (mipmappedEntry is not null)
        {
            desc = mipmappedEntry.Desc;
            elementSize = mipmappedEntry.ElementSize;
            componentCount = mipmappedEntry.ComponentCount;
            flags = mipmappedEntry.Flags;
            levelCount = mipmappedEntry.LevelCount;
            extent = mipmappedEntry.Extent;
            return;
        }

        var entry = arrayEntry ?? throw new UnreachableException("Array resource must provide a non-null arrayEntry.");
        desc = entry.Desc;
        elementSize = entry.ElementSize;
        componentCount = entry.ComponentCount;
        flags = entry.Flags;
        levelCount = 1u;
        extent = entry.Extent;
    }

    private static void ValidateRanges(
        cudaExtent extent,
        uint flags,
        uint levelCount,
        cudaResourceViewDesc viewDesc,
        string paramName)
    {
        // UGG override: UGG7001
        // Why: non-mipmapped resources have exactly 1 level (level 0).
        if (levelCount == 1)
        {
            if (viewDesc.firstMipmapLevel != 0 || viewDesc.lastMipmapLevel != 0)
            {
                throw new ArgumentException("Mipmap level range must be zero for non-mipmapped resources.", paramName);
            }
        }
        else if (viewDesc.firstMipmapLevel > viewDesc.lastMipmapLevel || viewDesc.lastMipmapLevel >= levelCount)
        {
            throw new ArgumentException("Resource view mipmap level range is out of bounds.", paramName);
        }

        var hasLayers = (flags & (CudaCalls.cudaArrayLayered | CudaCalls.cudaArrayCubemap)) != 0;
        if (!hasLayers)
        {
            if (viewDesc.firstLayer != 0 || viewDesc.lastLayer != 0)
            {
                throw new ArgumentException("Layer range must be zero for non-layered resources.", paramName);
            }
        }
        else if (viewDesc.firstLayer > viewDesc.lastLayer || viewDesc.lastLayer >= (uint)extent.depth)
        {
            throw new ArgumentException("Resource view layer range is out of bounds.", paramName);
        }
    }

    private static void ValidateSameExtent(cudaExtent baseExtent, cudaResourceViewDesc viewDesc, string paramName)
    {
        if (viewDesc.width != baseExtent.width || viewDesc.height != baseExtent.height || viewDesc.depth != baseExtent.depth)
        {
            throw new ArgumentException("Resource view dimensions must match the underlying array dimensions.", paramName);
        }
    }

    private static void ValidateBcView(
        cudaChannelFormatDesc baseDesc,
        cudaExtent baseExtent,
        cudaResourceViewDesc viewDesc,
        int requiredChannels,
        string paramName)
    {
        var isUint2 = baseDesc is { f: cudaChannelFormatKind.cudaChannelFormatKindUnsigned, x: Bits32, y: Bits32, z: 0, w: 0 };
        var isUint4 = baseDesc is { f: cudaChannelFormatKind.cudaChannelFormatKindUnsigned, x: Bits32, y: Bits32, z: Bits32, w: Bits32 };
        // UGG override: UGG7001
        // Why: 64-bit BC1/BC4 blocks map to 2-channel uint2 arrays and 128-bit BC blocks map to 4-channel uint4 arrays.
        if ((requiredChannels == 2 && !isUint2) || (requiredChannels == Channels4 && !isUint4))
        {
            throw new ArgumentException("Block-compressed resource view requires a matching unsigned 32-bit 2- or 4-channel array.", paramName);
        }

        if (baseExtent.height == 0
            || baseExtent.width > nuint.MaxValue / BcTexelFactor
            || baseExtent.height > nuint.MaxValue / BcTexelFactor
            || viewDesc.width != baseExtent.width * BcTexelFactor
            || viewDesc.height != baseExtent.height * BcTexelFactor
            || viewDesc.depth != baseExtent.depth)
        {
            throw new ArgumentException("Block-compressed resource view width and height must be 4 times the underlying array dimensions.", paramName);
        }
    }

    private static bool TryMapBlockCompressedFormat(
        cudaResourceViewFormat format,
        out cudaChannelFormatDesc desc,
        out int requiredChannels)
    {
        switch (format)
        {
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed1:
                desc = new cudaChannelFormatDesc { x = Bits8, y = Bits8, z = Bits8, w = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1 };
                requiredChannels = 2;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed2:
                desc = new cudaChannelFormatDesc { x = Bits8, y = Bits8, z = Bits8, w = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2 };
                requiredChannels = Channels4;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed3:
                desc = new cudaChannelFormatDesc { x = Bits8, y = Bits8, z = Bits8, w = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3 };
                requiredChannels = Channels4;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed4:
                desc = new cudaChannelFormatDesc { x = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4 };
                requiredChannels = 2;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatSignedBlockCompressed4:
                desc = new cudaChannelFormatDesc { x = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4 };
                requiredChannels = 2;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed5:
                desc = new cudaChannelFormatDesc { x = Bits8, y = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5 };
                requiredChannels = Channels4;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatSignedBlockCompressed5:
                desc = new cudaChannelFormatDesc { x = Bits8, y = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed5 };
                requiredChannels = Channels4;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed6H:
                desc = new cudaChannelFormatDesc { x = Bits16, y = Bits16, z = Bits16, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H };
                requiredChannels = Channels4;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatSignedBlockCompressed6H:
                desc = new cudaChannelFormatDesc { x = Bits16, y = Bits16, z = Bits16, f = cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H };
                requiredChannels = Channels4;
                return true;
            case cudaResourceViewFormat.cudaResViewFormatUnsignedBlockCompressed7:
                desc = new cudaChannelFormatDesc { x = Bits8, y = Bits8, z = Bits8, w = Bits8, f = cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7 };
                requiredChannels = Channels4;
                return true;
            default:
                desc = default;
                requiredChannels = 0;
                return false;
        }
    }

    private static cudaChannelFormatDesc MapElementFormat(cudaResourceViewFormat format, string paramName) => format switch
    {
        cudaResourceViewFormat.cudaResViewFormatUnsignedChar1 => MakeDesc(Bits8, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedChar2 => MakeDesc(Bits8, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedChar4 => MakeDesc(Bits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatSignedChar1 => MakeDesc(Bits8, 1, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedChar2 => MakeDesc(Bits8, 2, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedChar4 => MakeDesc(Bits8, Channels4, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedShort1 => MakeDesc(Bits16, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedShort2 => MakeDesc(Bits16, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedShort4 => MakeDesc(Bits16, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatSignedShort1 => MakeDesc(Bits16, 1, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedShort2 => MakeDesc(Bits16, 2, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedShort4 => MakeDesc(Bits16, Channels4, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedInt1 => MakeDesc(Bits32, 1, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedInt2 => MakeDesc(Bits32, 2, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatUnsignedInt4 => MakeDesc(Bits32, Channels4, cudaChannelFormatKind.cudaChannelFormatKindUnsigned),
        cudaResourceViewFormat.cudaResViewFormatSignedInt1 => MakeDesc(Bits32, 1, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedInt2 => MakeDesc(Bits32, 2, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatSignedInt4 => MakeDesc(Bits32, Channels4, cudaChannelFormatKind.cudaChannelFormatKindSigned),
        cudaResourceViewFormat.cudaResViewFormatHalf1 => MakeDesc(Bits16, 1, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatHalf2 => MakeDesc(Bits16, 2, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatHalf4 => MakeDesc(Bits16, Channels4, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatFloat1 => MakeDesc(Bits32, 1, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatFloat2 => MakeDesc(Bits32, 2, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        cudaResourceViewFormat.cudaResViewFormatFloat4 => MakeDesc(Bits32, Channels4, cudaChannelFormatKind.cudaChannelFormatKindFloat),
        _ => throw new ArgumentException("Invalid resource view format.", paramName),
    };

    private static cudaChannelFormatDesc MakeDesc(int bits, int channels, cudaChannelFormatKind kind)
    {
        // UGG override: UGG7001
        // Why: 2- and 4-channel formats populate the y component while 1-channel formats set y to 0.
        var yBits = channels >= 2 ? bits : 0;
        return new()
        {
            x = bits,
            y = yBits,
            z = channels >= Channels4 ? bits : 0,
            w = channels >= Channels4 ? bits : 0,
            f = kind,
        };
    }
}
