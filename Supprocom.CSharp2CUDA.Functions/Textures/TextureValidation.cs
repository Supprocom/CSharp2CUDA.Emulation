using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

internal static class TextureValidation
{
    // UGG override: UGG7001
    // Why: these are the fixed channel bit widths, block dimensions, block byte sizes, and bits-per-byte counts specified by CUDA and Khronos DFS v1.3.1.
    private const int
        ChannelBits2 = 2,
        ChannelBits8 = 8,
        ChannelBits10 = 10,
        ChannelBits16 = 16,
        ChannelBits32 = 32,
        BitsPerByte = 8,
        BcBlockDimension = 4,
        BcBlockBytesSmall = 8,
        BcBlockBytesLarge = 16,
        Packed422ElementBytes = 2,
        Packed444ElementBytes = 4,
        Packed1010102ElementBytes = 4,
        PackedComponents = 4,
        PlanarComponents = 3;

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
        | CudaCalls.cudaArrayTextureGather
        | CudaCalls.cudaArraySparse;

    // The types a channel descriptor can be made from.
    private static readonly (Type Type, cudaChannelFormatKind Kind, int Bits, int Channels)[] ElementTypes =
    [
        (typeof(sbyte), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits8, 1),
        (typeof(char1), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits8, 1),
        (typeof(char2), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits8, 2),
        (typeof(char4), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits8, PackedComponents),
        (typeof(byte), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits8, 1),
        (typeof(uchar1), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits8, 1),
        (typeof(uchar2), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits8, 2),
        (typeof(uchar4), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits8, PackedComponents),
        (typeof(short), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits16, 1),
        (typeof(short1), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits16, 1),
        (typeof(short2), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits16, 2),
        (typeof(short4), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits16, PackedComponents),
        (typeof(ushort), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits16, 1),
        (typeof(ushort1), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits16, 1),
        (typeof(ushort2), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits16, 2),
        (typeof(ushort4), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits16, PackedComponents),
        (typeof(int), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits32, 1),
        (typeof(int1), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits32, 1),
        (typeof(int2), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits32, 2),
        (typeof(int4), cudaChannelFormatKind.cudaChannelFormatKindSigned, ChannelBits32, PackedComponents),
        (typeof(uint), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits32, 1),
        (typeof(uint1), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits32, 1),
        (typeof(uint2), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits32, 2),
        (typeof(uint4), cudaChannelFormatKind.cudaChannelFormatKindUnsigned, ChannelBits32, PackedComponents),
        (typeof(float), cudaChannelFormatKind.cudaChannelFormatKindFloat, ChannelBits32, 1),
        (typeof(float1), cudaChannelFormatKind.cudaChannelFormatKindFloat, ChannelBits32, 1),
        (typeof(float2), cudaChannelFormatKind.cudaChannelFormatKindFloat, ChannelBits32, 2),
        (typeof(float4), cudaChannelFormatKind.cudaChannelFormatKindFloat, ChannelBits32, PackedComponents),
        (typeof(Half), cudaChannelFormatKind.cudaChannelFormatKindFloat, ChannelBits16, 1),
        (typeof(Half2), cudaChannelFormatKind.cudaChannelFormatKindFloat, ChannelBits16, 2),
    ];

    // The descriptor of T, looked up once per type; all zero when T isn't a channel element type.
    internal static class ChannelElement<T>
    {
        public static readonly cudaChannelFormatDesc Desc = Find(typeof(T));
    }

    private static cudaChannelFormatDesc Find(Type type)
    {
        foreach (var (candidate, kind, bits, channels) in ElementTypes)
        {
            if (candidate == type)
            {
                var second = channels >= 2 ? bits : 0;
                var rest = channels == PackedComponents ? bits : 0;
                return new() { x = bits, y = second, z = rest, w = rest, f = kind };
            }
        }

        return default;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct PlaneSpec(
        nuint OffsetBytes,
        nuint Width,
        nuint Height,
        nuint RowPitchBytes,
        int BitsPerChannel,
        int Channels,
        nuint ElementSize);

    public static bool IsBlockCompressed(cudaChannelFormatKind kind) =>
        kind is >= cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1
            and <= cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB;

    public static bool IsMultiPlanar(cudaChannelFormatKind kind) =>
        kind == cudaChannelFormatKind.cudaChannelFormatKindNV12
        || kind is >= cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar420
            and <= cudaChannelFormatKind.cudaChannelFormatKindUnsigned16Planar444;

    public static bool IsParentCopyAllowed(cudaChannelFormatKind kind) =>
        kind is cudaChannelFormatKind.cudaChannelFormatKindNV12
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar420;

    public static bool IsPacked422(cudaChannelFormatKind kind) =>
        kind == cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed422;

    public static bool IsPacked444(cudaChannelFormatKind kind) =>
        kind == cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed444;

    public static bool Is1010102(cudaChannelFormatKind kind) =>
        kind == cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized1010102;

    public static nuint GetBlockBytes(cudaChannelFormatKind kind) => kind switch
    {
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4 => BcBlockBytesSmall,
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed5
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB => BcBlockBytesLarge,
        _ => 0,
    };

    public static bool IsChannelElementType<T>() => ChannelElement<T>.Desc.x != 0;

    public static void ValidateChannelDesc(
        cudaChannelFormatDesc desc,
        string paramName,
        out nuint elementSize,
        out int componentCount)
    {
        if (!IsValidChannelDesc(desc))
        {
            throw new ArgumentException("Invalid or unsupported channel format descriptor.", paramName);
        }

        if (IsBlockCompressed(desc.f))
        {
            elementSize = GetBlockBytes(desc.f);
            componentCount = desc.y == 0 ? 1 : desc.z == 0 ? 2 : desc.w == 0 ? PlanarComponents : PackedComponents;
            return;
        }

        if (Is1010102(desc.f))
        {
            elementSize = Packed1010102ElementBytes;
            componentCount = PackedComponents;
            return;
        }

        if (IsPacked422(desc.f))
        {
            elementSize = Packed422ElementBytes;
            componentCount = PackedComponents;
            return;
        }

        if (IsPacked444(desc.f))
        {
            elementSize = Packed444ElementBytes;
            componentCount = PackedComponents;
            return;
        }

        if (IsMultiPlanar(desc.f))
        {
            elementSize = (nuint)(desc.x / BitsPerByte);
            componentCount = PlanarComponents;
            return;
        }

        componentCount = desc.y == 0 ? 1 : desc.z == 0 ? 2 : PackedComponents;
        elementSize = (nuint)(componentCount * (desc.x / BitsPerByte));
    }

    public static void ValidateArrayFlags(uint flags, string paramName)
    {
        if ((flags & ~ValidArrayFlags) != 0)
        {
            throw new ArgumentException("Unsupported CUDA array creation flag.", paramName);
        }
    }

    public static void ValidateArrayExtent(
        cudaExtent extent,
        uint flags,
        cudaChannelFormatKind kind,
        string paramName)
    {
        if (extent.width == 0)
        {
            throw new ArgumentException("Array width must be greater than zero.", paramName);
        }

        var isLayered = (flags & CudaCalls.cudaArrayLayered) != 0;
        var isCubemap = (flags & CudaCalls.cudaArrayCubemap) != 0;
        var isSparse = (flags & CudaCalls.cudaArraySparse) != 0;

        if (IsMultiPlanar(kind))
        {
            ValidatePlanarExtent(extent, kind, isLayered, isCubemap, isSparse, paramName);
            return;
        }

        if (IsBlockCompressed(kind))
        {
            if (isSparse)
            {
                throw new ArgumentException("Sparse allocation is not supported for block-compressed arrays.", nameof(flags));
            }

            if (extent.width % BcBlockDimension != 0 || extent.height == 0 || extent.height % BcBlockDimension != 0)
            {
                throw new ArgumentException("Block-compressed array width and height must be positive multiples of 4.", paramName);
            }
        }
        else if (IsPacked422(kind) && extent.width % 2 != 0)
        {
            throw new ArgumentException("Packed 4:2:2 array width must be even.", paramName);
        }

        if (isCubemap)
        {
            ValidateCubemapExtent(extent, isLayered, paramName);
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

    public static nuint ComputeArrayStorage(
        cudaExtent extent,
        cudaChannelFormatKind kind,
        nuint elementSize,
        string paramName,
        out nuint rowPitchBytes,
        out nuint storageRows,
        out nuint blockBytes)
    {
        var slices = extent.depth == 0 ? 1 : extent.depth;
        if (IsBlockCompressed(kind))
        {
            blockBytes = GetBlockBytes(kind);
            var blocksX = ((extent.width - 1) / BcBlockDimension) + 1;
            var blocksY = ((extent.height - 1) / BcBlockDimension) + 1;
            rowPitchBytes = MultiplyChecked(blocksX, blockBytes, paramName);
            storageRows = blocksY;
            var bcSlice = MultiplyChecked(rowPitchBytes, storageRows, paramName);
            return MultiplyChecked(bcSlice, slices, paramName);
        }

        blockBytes = 0;
        var rows = extent.height == 0 ? 1 : extent.height;
        rowPitchBytes = MultiplyChecked(extent.width, elementSize, paramName);
        storageRows = rows;
        var sliceBytes = MultiplyChecked(rowPitchBytes, storageRows, paramName);
        return MultiplyChecked(sliceBytes, slices, paramName);
    }

    public static PlaneSpec[] ComputePlanarLayout(
        cudaChannelFormatDesc desc,
        cudaExtent extent,
        string paramName,
        out nuint totalBytes,
        out nuint parentRowPitchBytes,
        out nuint parentStorageRows)
    {
        var bits = desc.x;
        var sampleBytes = (nuint)(bits / BitsPerByte);
        var w = extent.width;
        var h = extent.height;
        var (subX, subY, semiPlanar) = GetSubsampling(desc.f);
        var chromaW = w / subX;
        var chromaH = h / subY;
        var yRowBytes = MultiplyChecked(w, sampleBytes, paramName);
        var ySize = MultiplyChecked(yRowBytes, h, paramName);
        parentRowPitchBytes = yRowBytes;

        if (semiPlanar)
        {
            var uvElem = MultiplyChecked(sampleBytes, 2, paramName);
            var uvRowBytes = MultiplyChecked(chromaW, uvElem, paramName);
            var uvSize = MultiplyChecked(uvRowBytes, chromaH, paramName);
            totalBytes = AddChecked(ySize, uvSize, paramName);
            parentStorageRows = AddChecked(h, chromaH, paramName);
            return
            [
                new(0, w, h, yRowBytes, bits, 1, sampleBytes),
                new(ySize, chromaW, chromaH, uvRowBytes, bits, 2, uvElem),
            ];
        }

        var cRowBytes = MultiplyChecked(chromaW, sampleBytes, paramName);
        var cSize = MultiplyChecked(cRowBytes, chromaH, paramName);
        var vOffset = AddChecked(ySize, cSize, paramName);
        totalBytes = AddChecked(vOffset, cSize, paramName);
        parentStorageRows = h;
        return
        [
            new(0, w, h, yRowBytes, bits, 1, sampleBytes),
            new(ySize, chromaW, chromaH, cRowBytes, bits, 1, sampleBytes),
            new(vOffset, chromaW, chromaH, cRowBytes, bits, 1, sampleBytes),
        ];
    }

    public static uint ComputeLevelCount(cudaExtent extent, uint flags, uint requestedLevels)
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

    public static cudaExtent ComputeLevelExtent(cudaExtent baseExtent, uint flags, int level)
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
        cudaChannelFormatDesc channelDesc,
        cudaTextureDesc texDesc,
        string paramName)
    {
        ValidateTextureEnums(texDesc, paramName);
        if (resType == cudaResourceType.cudaResourceTypeMipmappedArray && texDesc.normalizedCoords == 0)
        {
            throw new ArgumentException("Mipmapped texture resources require normalized coordinates.", paramName);
        }

        if (resType != cudaResourceType.cudaResourceTypeLinear
            && texDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear
            && ReturnsIntegerType(channelDesc, texDesc.readMode))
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

    public static bool ReturnsIntegerType(cudaChannelFormatDesc desc, cudaTextureReadMode readMode) =>
        (desc.f is cudaChannelFormatKind.cudaChannelFormatKindSigned or cudaChannelFormatKind.cudaChannelFormatKindUnsigned
            && (desc.x == ChannelBits32 || readMode == cudaTextureReadMode.cudaReadModeElementType))
        || (desc.f == cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed444
            && readMode == cudaTextureReadMode.cudaReadModeElementType);

    private static bool IsValidChannelDesc(cudaChannelFormatDesc desc) => desc.f switch
    {
        cudaChannelFormatKind.cudaChannelFormatKindSigned or cudaChannelFormatKind.cudaChannelFormatKindUnsigned =>
            desc.x is ChannelBits8 or ChannelBits16 or ChannelBits32 && IsUniformTuple(desc, desc.x),
        cudaChannelFormatKind.cudaChannelFormatKindFloat =>
            desc.x is ChannelBits16 or ChannelBits32 && IsUniformTuple(desc, desc.x),
        cudaChannelFormatKind.cudaChannelFormatKindNV12
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar444
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Planar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Planar422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Planar444 =>
            desc is { x: ChannelBits8, y: ChannelBits8, z: ChannelBits8, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar444
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16Planar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16Planar422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16Planar444 =>
            desc is { x: ChannelBits16, y: ChannelBits16, z: ChannelBits16, w: 0 },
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
        _ => IsValidExtendedChannelDesc(desc),
    };

    private static bool IsValidExtendedChannelDesc(cudaChannelFormatDesc desc) => desc.f switch
    {
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed444 =>
            desc is { x: ChannelBits8, y: ChannelBits8, z: ChannelBits8, w: ChannelBits8 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4 =>
            desc is { x: ChannelBits8, y: 0, z: 0, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed5 =>
            desc is { x: ChannelBits8, y: ChannelBits8, z: 0, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H =>
            desc is { x: ChannelBits16, y: ChannelBits16, z: ChannelBits16, w: 0 },
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized1010102 =>
            desc is { x: ChannelBits10, y: ChannelBits10, z: ChannelBits10, w: ChannelBits2 },
        _ => false,
    };

    private static (nuint SubX, nuint SubY, bool SemiPlanar) GetSubsampling(cudaChannelFormatKind kind) => kind switch
    {
        cudaChannelFormatKind.cudaChannelFormatKindNV12
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar420 => (2, 2, true),
        cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar422 => (2, 1, true),
        cudaChannelFormatKind.cudaChannelFormatKindUnsigned8SemiPlanar444
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16SemiPlanar444 => (1, 1, true),
        cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Planar420
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16Planar420 => (2, 2, false),
        cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Planar422
            or cudaChannelFormatKind.cudaChannelFormatKindUnsigned16Planar422 => (2, 1, false),
        _ => (1, 1, false),
    };

    private static void ValidatePlanarExtent(
        cudaExtent extent,
        cudaChannelFormatKind kind,
        bool isLayered,
        bool isCubemap,
        bool isSparse,
        string paramName)
    {
        if (isLayered || isCubemap || isSparse)
        {
            throw new ArgumentException("Multi-planar arrays do not support layered, cubemap, or sparse flags.", paramName);
        }

        if (extent.height == 0 || extent.depth != 0)
        {
            throw new ArgumentException("Multi-planar arrays must be 2D.", paramName);
        }

        var (subX, subY, _) = GetSubsampling(kind);
        if (extent.width % subX != 0 || extent.height % subY != 0)
        {
            throw new ArgumentException("Multi-planar array dimensions must be divisible by chroma subsampling.", paramName);
        }
    }

    private static bool IsUniformTuple(cudaChannelFormatDesc desc, int width) =>
        (desc.y == 0 && desc.z == 0 && desc.w == 0)
        || (desc.y == width && desc.z == 0 && desc.w == 0)
        || (desc.y == width && desc.z == width && desc.w == width);

    private static void ValidateCubemapExtent(cudaExtent extent, bool isLayered, string paramName)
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

    private static nuint MultiplyChecked(nuint left, nuint right, string paramName)
    {
        if (left != 0 && right > nuint.MaxValue / left)
        {
            throw new ArgumentException("Array size overflows addressable memory.", paramName);
        }

        return left * right;
    }

    private static nuint AddChecked(nuint left, nuint right, string paramName)
    {
        if (right > nuint.MaxValue - left)
        {
            throw new ArgumentException("Array size overflows addressable memory.", paramName);
        }

        return left + right;
    }

    private static void ValidateTextureEnums(cudaTextureDesc texDesc, string paramName)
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

        // UGG override: UGG7001
        // Why: CUDA texture descriptors store addressMode for 3 coordinate axes (x, y, z).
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
        // UGG override: UGG7001
        // Why: CUDA texture descriptors store addressMode for 3 coordinate axes (x, y, z).
        for (var i = 0; i < 3; i++)
        {
            if (addressMode[i] is cudaTextureAddressMode.cudaAddressModeWrap or cudaTextureAddressMode.cudaAddressModeMirror)
            {
                addressMode[i] = cudaTextureAddressMode.cudaAddressModeClamp;
            }
        }
    }
}
