using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TextureValidation
{
    // UGG override: UGG7001
    // Why: these are the fixed channel bit widths and bits-per-byte count specified by the CUDA Runtime API.
    private const int
        ChannelBits8 = 8,
        ChannelBits16 = 16,
        ChannelBits32 = 32,
        BitsPerByte = 8;

    // UGG override: UGG7001
    // Why: a cubemap always has 6 faces.
    private const nuint CubemapFaces = 6;

    // UGG override: UGG7001
    // Why: CUDA clamps maxAnisotropy to the range 1..16 on texture object creation.
    private const uint
        MinAnisotropy = 1,
        MaxAnisotropy = 16;

    private const uint ValidArrayFlags =
        CudaCalls.cudaArrayLayered
        | CudaCalls.cudaArraySurfaceLoadStore
        | CudaCalls.cudaArrayCubemap
        | CudaCalls.cudaArrayTextureGather;

    public static void ValidateChannelDesc(
        in cudaChannelFormatDesc desc,
        string paramName,
        out nuint elementSize,
        out int componentCount)
    {
        if (!IsValidChannelDesc(in desc))
        {
            throw new ArgumentException("Invalid or unsupported channel format descriptor.", paramName);
        }

        componentCount = desc.y == 0 ? 1 : desc.z == 0 ? 2 : 4;
        elementSize = (nuint)(componentCount * (desc.x / BitsPerByte));
    }

    public static void ValidateArrayFlags(uint flags, string paramName)
    {
        if ((flags & ~ValidArrayFlags) != 0)
        {
            throw new ArgumentException("Unsupported CUDA array creation flag.", paramName);
        }
    }

    public static void ValidateArrayExtent(in cudaExtent extent, uint flags, string paramName)
    {
        if (extent.width == 0)
        {
            throw new ArgumentException("Array width must be greater than zero.", paramName);
        }

        var isLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        var isCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        if (isCubemap)
        {
            ValidateCubemapExtent(in extent, isLayered, paramName);
        }
        else if (isLayered)
        {
            if (extent.depth == 0)
            {
                throw new ArgumentException("Layered array depth (layer count) must be greater than zero.", paramName);
            }
        }
        else if (extent.height == 0 && extent.depth != 0)
        {
            throw new ArgumentException("Non-layered array with zero height cannot have non-zero depth.", paramName);
        }
    }

    public static nuint ComputeArrayBytes(in cudaExtent extent, nuint elementSize, string paramName)
    {
        var rows = extent.height == 0 ? 1 : extent.height;
        var slices = extent.depth == 0 ? 1 : extent.depth;
        if (elementSize > nuint.MaxValue / extent.width)
        {
            throw new ArgumentException("Array size overflows addressable memory.", paramName);
        }

        var rowBytes = extent.width * elementSize;
        if (rows > nuint.MaxValue / rowBytes)
        {
            throw new ArgumentException("Array size overflows addressable memory.", paramName);
        }

        var sliceBytes = rowBytes * rows;
        if (slices > nuint.MaxValue / sliceBytes)
        {
            throw new ArgumentException("Array size overflows addressable memory.", paramName);
        }

        return sliceBytes * slices;
    }

    public static uint ComputeLevelCount(in cudaExtent extent, uint flags, uint requestedLevels)
    {
        if (requestedLevels == 0)
        {
            return 1;
        }

        var isLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        var isCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        var largest = extent.width > extent.height ? extent.width : extent.height;
        if (!isLayered && !isCubemap && extent.depth > largest)
        {
            largest = extent.depth;
        }

        var maxLevels = 1U + (uint)BitOperations.Log2((ulong)largest);
        return requestedLevels > maxLevels ? maxLevels : requestedLevels;
    }

    public static cudaExtent ComputeLevelExtent(in cudaExtent baseExtent, uint flags, int level)
    {
        var isLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        var isCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        var width = ShrinkDimension(baseExtent.width, level);
        var height = baseExtent.height == 0 ? 0 : ShrinkDimension(baseExtent.height, level);
        var depth = isLayered || isCubemap
            ? baseExtent.depth
            : baseExtent.depth == 0 ? 0 : ShrinkDimension(baseExtent.depth, level);
        return new cudaExtent { width = width, height = height, depth = depth };
    }

    public static void ValidateMemcpyKind(cudaMemcpyKind kind, string paramName)
    {
        if ((uint)kind > (uint)cudaMemcpyKind.cudaMemcpyDefault)
        {
            throw new ArgumentException("Invalid memory copy kind.", paramName);
        }
    }

    public static cudaTextureDesc ValidateAndNormalizeTextureDesc(
        cudaResourceType resType,
        in cudaChannelFormatDesc channelDesc,
        in cudaTextureDesc texDesc,
        string paramName)
    {
        ValidateTextureEnums(in texDesc, paramName);
        if (resType == cudaResourceType.cudaResourceTypeMipmappedArray && texDesc.normalizedCoords == 0)
        {
            throw new ArgumentException("Mipmapped texture resources require normalized coordinates.", paramName);
        }

        if (resType != cudaResourceType.cudaResourceTypeLinear
            && texDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear
            && ReturnsIntegerType(in channelDesc, texDesc.readMode))
        {
            throw new ArgumentException(
                "Linear filtering is not supported when the texture fetch returns an integer type.",
                paramName);
        }

        var normalized = texDesc;
        if (resType != cudaResourceType.cudaResourceTypeLinear && normalized.normalizedCoords == 0)
        {
            ClampWrapAndMirror(ref normalized.addressMode);
        }

        normalized.maxAnisotropy = Math.Clamp(normalized.maxAnisotropy, MinAnisotropy, MaxAnisotropy);
        return normalized;
    }

    public static bool ReturnsIntegerType(in cudaChannelFormatDesc desc, cudaTextureReadMode readMode) =>
        desc.f is cudaChannelFormatKind.cudaChannelFormatKindSigned or cudaChannelFormatKind.cudaChannelFormatKindUnsigned
        && (desc.x == ChannelBits32 || readMode == cudaTextureReadMode.cudaReadModeElementType);

    private static bool IsValidChannelDesc(in cudaChannelFormatDesc desc) => desc.f switch
    {
        cudaChannelFormatKind.cudaChannelFormatKindSigned or cudaChannelFormatKind.cudaChannelFormatKindUnsigned =>
            desc.x is ChannelBits8 or ChannelBits16 or ChannelBits32 && IsUniformTuple(in desc, desc.x),
        cudaChannelFormatKind.cudaChannelFormatKindFloat =>
            desc.x is ChannelBits16 or ChannelBits32 && IsUniformTuple(in desc, desc.x),
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X1
            or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized8X1 =>
            desc is { x: ChannelBits8, y: 0, z: 0, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X2
            or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized8X2 =>
            desc is { x: ChannelBits8, y: ChannelBits8, z: 0, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X4
            or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized8X4 =>
            desc is { x: ChannelBits8, y: ChannelBits8, z: ChannelBits8, w: ChannelBits8 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized16X1
            or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized16X1 =>
            desc is { x: ChannelBits16, y: 0, z: 0, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized16X2
            or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized16X2 =>
            desc is { x: ChannelBits16, y: ChannelBits16, z: 0, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized16X4
            or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized16X4 =>
            desc is { x: ChannelBits16, y: ChannelBits16, z: ChannelBits16, w: ChannelBits16 },
        _ => false,
    };

    private static bool IsUniformTuple(in cudaChannelFormatDesc desc, int width) =>
        (desc.y == 0 && desc.z == 0 && desc.w == 0)
        || (desc.y == width && desc.z == 0 && desc.w == 0)
        || (desc.y == width && desc.z == width && desc.w == width);

    private static void ValidateCubemapExtent(in cudaExtent extent, bool isLayered, string paramName)
    {
        if (extent.height != extent.width)
        {
            throw new ArgumentException("Cubemap array width and height must be equal.", paramName);
        }

        var validDepth = isLayered
            ? extent.depth != 0 && extent.depth % CubemapFaces == 0
            : extent.depth == CubemapFaces;
        if (!validDepth)
        {
            throw new ArgumentException(
                isLayered
                    ? "Layered cubemap depth must be a positive multiple of 6."
                    : "Cubemap depth must be 6.",
                paramName);
        }
    }

    private static nuint ShrinkDimension(nuint size, int level)
    {
        var shifted = size >> level;
        return shifted == 0 ? 1 : shifted;
    }

    private static void ValidateTextureEnums(in cudaTextureDesc texDesc, string paramName)
    {
        if ((uint)texDesc.filterMode > (uint)cudaTextureFilterMode.cudaFilterModeLinear)
        {
            throw new ArgumentException("Invalid texture filter mode.", paramName);
        }

        if ((uint)texDesc.readMode > (uint)cudaTextureReadMode.cudaReadModeNormalizedFloat)
        {
            throw new ArgumentException("Invalid texture read mode.", paramName);
        }

        if ((uint)texDesc.mipmapFilterMode > (uint)cudaTextureFilterMode.cudaFilterModeLinear)
        {
            throw new ArgumentException("Invalid mipmap filter mode.", paramName);
        }

        for (var i = 0; i < 3; i++)
        {
            if ((uint)texDesc.addressMode[i] > (uint)cudaTextureAddressMode.cudaAddressModeBorder)
            {
                throw new ArgumentException("Invalid texture address mode.", paramName);
            }
        }
    }

    private static void ClampWrapAndMirror(ref cudaTextureAddressMode3 addressMode)
    {
        for (var i = 0; i < 3; i++)
        {
            if (addressMode[i] is cudaTextureAddressMode.cudaAddressModeWrap or cudaTextureAddressMode.cudaAddressModeMirror)
            {
                addressMode[i] = cudaTextureAddressMode.cudaAddressModeClamp;
            }
        }
    }
}
