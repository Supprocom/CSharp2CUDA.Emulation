using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Exact block-compressed (BC1-BC7, BC6H), packed 10:10:10:2 / 4:4:4, and sRGB decoders
/// following the Khronos Data Format Specification v1.3.1 sections 18 to 20.
/// </summary>
internal static unsafe class BlockCompression
{
    // UGG override: UGG7001
    // Why: these are the fixed block sizes, shift counts, normalization divisors, and bit masks specified by Khronos DFS v1.3.1 sections 18 to 20 and DXGI 10:10:10:2.
    private const int
        BlockDimension = 4,
        BlockBytesSmall = 8,
        MaxSrgbIndex = 255,
        BitsPerByte = 8,
        Rgb5Max = 31,
        Rgb6Max = 63,
        Bc4UnsignedMax = 255,
        Bc4SignedMax = 127,
        Bc4SignedClamp = -127,
        Bc2AlphaMax = 15,
        BcInterpBias = 32,
        BcInterpShift = 6,
        BcOneSubsetIndexStart = 65,
        BcTwoSubsetIndexStart = 82,
        BcTwoSubsetPartitionShift = 77,
        Bc6hFinishScale = 31,
        Bc6hUnsignedFinishShift = 6,
        Bc6hSignedFinishShift = 5,
        Bc6hSignBit16 = 0x8000,
        Bc6hUnqBias = 0x4000,
        Bc6hUnqShift = 15,
        Bc6hUnsignedUnqMax = 0xFFFF,
        Bc6hSignedUnqMax = 0x7FFF,
        Bc6hReservedModeMask = 0x1F,
        Bc6hShortModeMask = 0x03,
        Bc6hEndpointCountMax = 12,
        Bc7MaxEndpoints = 6,
        Packed10Max = 1023,
        Packed2Max = 3;

    private const uint
        Rgb5Mask = 0x1F,
        Rgb6Mask = 0x3F,
        NibbleMask = 0x0F,
        Index2Mask = 0x03,
        Index3Mask = 0x07,
        TenBitMask = 0x3FF,
        TwoBitMask = 0x03,
        ByteMask = 0xFF;

    private const double
        SrgbScale = 255.0,
        SrgbHalf = 0.5;

    /// <summary>Converts an 8-bit sRGB index (0..255) to its exact IEC 61966-2-1 linear float value.</summary>
    public static float SrgbToLinear(int index) =>
        BitConverter.UInt32BitsToSingle(BlockCompressionTables.SrgbTableBits[index]);

    /// <summary>Rounds a linear-range BC RGB component to 8 bits and maps it through the sRGB lookup table.</summary>
    public static float SrgbFromFloat(float value)
    {
        var index = (int)Math.Floor(((double)value * SrgbScale) + SrgbHalf);
        return SrgbToLinear(Math.Clamp(index, 0, MaxSrgbIndex));
    }

    /// <summary>Decodes one texel (x, y) from a block-compressed array slice stored in rows of blocks.</summary>
    public static float4 DecodeTexel(
        byte* sliceData,
        nuint rowPitchBytes,
        cudaChannelFormatKind kind,
        int x,
        int y,
        bool srgb)
    {
        var blockBytes = TextureValidation.GetBlockBytes(kind);
        var blockX = x / BlockDimension;
        var blockY = y / BlockDimension;
        var localX = x % BlockDimension;
        var localY = y % BlockDimension;
        var blockPtr = sliceData + ((nuint)blockY * rowPitchBytes) + ((nuint)blockX * blockBytes);
        var block = new ReadOnlySpan<byte>(blockPtr, (int)blockBytes);
        return DecodeBlock(block, kind, localX, localY, srgb);
    }

    /// <summary>Decodes local texel (localX, localY) in [0..3] x [0..3] from a single compressed block.</summary>
    public static float4 DecodeBlock(
        ReadOnlySpan<byte> block,
        cudaChannelFormatKind kind,
        int localX,
        int localY,
        bool srgb)
    {
        var texelIndex = (localY * BlockDimension) + localX;
        var applySrgb = srgb || IsSrgbKind(kind);
        return kind switch
        {
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1SRGB =>
                ApplyOptionalSrgb(DecodeBc1Rgb(block, texelIndex, false), applySrgb),
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2SRGB =>
                ApplyOptionalSrgb(DecodeBc2(block, texelIndex), applySrgb),
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3SRGB =>
                ApplyOptionalSrgb(DecodeBc3(block, texelIndex), applySrgb),
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4 =>
                new float4 { x = DecodeBc4Unsigned(block, texelIndex), y = 0f, z = 0f, w = 1f },
            cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4 =>
                new float4 { x = DecodeBc4Signed(block, texelIndex), y = 0f, z = 0f, w = 1f },
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5 =>
                new float4
                {
                    x = DecodeBc4Unsigned(block.Slice(0, BlockBytesSmall), texelIndex),
                    y = DecodeBc4Unsigned(block.Slice(BlockBytesSmall, BlockBytesSmall), texelIndex),
                    z = 0f,
                    w = 1f,
                },
            cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed5 =>
                new float4
                {
                    x = DecodeBc4Signed(block.Slice(0, BlockBytesSmall), texelIndex),
                    y = DecodeBc4Signed(block.Slice(BlockBytesSmall, BlockBytesSmall), texelIndex),
                    z = 0f,
                    w = 1f,
                },
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H =>
                DecodeBc6h(block, texelIndex, false),
            cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H =>
                DecodeBc6h(block, texelIndex, true),
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB =>
                DecodeBc7(block, texelIndex, applySrgb),
            _ => throw new ArgumentException("Channel format kind is not block-compressed.", nameof(kind)),
        };
    }

    /// <summary>Decodes a packed 32-bit R10G10B10A2 word (x in bits 0..9, y 10..19, z 20..29, w 30..31).</summary>
    public static float4 DecodePacked1010102(uint word)
    {
        var x = word & TenBitMask;
        var y = (word >> 10) & TenBitMask;
        var z = (word >> 20) & TenBitMask;
        var w = (word >> 30) & TwoBitMask;
        return new float4
        {
            x = (float)((double)x / Packed10Max),
            y = (float)((double)y / Packed10Max),
            z = (float)((double)z / Packed10Max),
            w = (float)((double)w / Packed2Max),
        };
    }

    /// <summary>Unpacks a 32-bit 4:4:4 word into four unsigned 8-bit components in stored byte order.</summary>
    public static uchar4 DecodePacked444(uint word) => new()
    {
        x = (byte)(word & ByteMask),
        y = (byte)((word >> 8) & ByteMask),
        z = (byte)((word >> 16) & ByteMask),
        w = (byte)((word >> 24) & ByteMask),
    };

    private static bool IsSrgbKind(cudaChannelFormatKind kind) => kind is
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1SRGB
        or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2SRGB
        or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3SRGB
        or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB;

    private static float4 ApplyOptionalSrgb(float4 color, bool srgb) =>
        srgb
            ? new float4
            {
                x = SrgbFromFloat(color.x),
                y = SrgbFromFloat(color.y),
                z = SrgbFromFloat(color.z),
                w = color.w,
            }
            : color;

    private static float4 DecodeBc1Rgb(ReadOnlySpan<byte> block, int texelIndex, bool forceFourColor)
    {
        var c0 = ReadUInt16LE(block);
        var c1 = ReadUInt16LE(block[2..]);
        var indices = ReadUInt32LE(block[4..]);
        var code = (indices >> (2 * texelIndex)) & Index2Mask;

        var r0 = (int)((c0 >> 11) & Rgb5Mask);
        var g0 = (int)((c0 >> 5) & Rgb6Mask);
        var b0 = (int)(c0 & Rgb5Mask);
        var r1 = (int)((c1 >> 11) & Rgb5Mask);
        var g1 = (int)((c1 >> 5) & Rgb6Mask);
        var b1 = (int)(c1 & Rgb5Mask);

        if (code == 0)
        {
            return MakeRgb565(r0, g0, b0, 1, 1f);
        }

        // UGG override: UGG7001
        // Why: BC1-BC3 color indices are 2-bit codes (0..3) defined by Khronos DFS v1.3.1 section 18.1.
        if (code == 1)
        {
            return MakeRgb565(r1, g1, b1, 1, 1f);
        }

        if (forceFourColor || c0 > c1)
        {
            // UGG override: UGG7001
            // Why: BC1-BC3 color indices are 2-bit codes (0..3) defined by Khronos DFS v1.3.1 section 18.1.
            return code == 2
                ? MakeRgb565((2 * r0) + r1, (2 * g0) + g1, (2 * b0) + b1, 3, 1f)
                : MakeRgb565(r0 + (2 * r1), g0 + (2 * g1), b0 + (2 * b1), 3, 1f);
        }

        // UGG override: UGG7001
        // Why: BC1-BC3 color indices are 2-bit codes (0..3) defined by Khronos DFS v1.3.1 section 18.1.
        return code == 2
            ? MakeRgb565(r0 + r1, g0 + g1, b0 + b1, 2, 1f)
            : new float4 { x = 0f, y = 0f, z = 0f, w = 0f };
    }

    private static float4 MakeRgb565(int r, int g, int b, int scale, float alpha) => new()
    {
        x = (float)((double)r / (Rgb5Max * scale)),
        y = (float)((double)g / (Rgb6Max * scale)),
        z = (float)((double)b / (Rgb5Max * scale)),
        w = alpha,
    };

    private static float4 DecodeBc2(ReadOnlySpan<byte> block, int texelIndex)
    {
        var alphaBits = ReadUInt64LE(block);
        var alpha4 = (int)((alphaBits >> (4 * texelIndex)) & NibbleMask);
        var color = DecodeBc1Rgb(block.Slice(BlockBytesSmall, BlockBytesSmall), texelIndex, true);
        color.w = (float)((double)alpha4 / Bc2AlphaMax);
        return color;
    }

    private static float4 DecodeBc3(ReadOnlySpan<byte> block, int texelIndex)
    {
        var alpha = DecodeBc4Unsigned(block.Slice(0, BlockBytesSmall), texelIndex);
        var color = DecodeBc1Rgb(block.Slice(BlockBytesSmall, BlockBytesSmall), texelIndex, true);
        color.w = alpha;
        return color;
    }

    private static float DecodeBc4Unsigned(ReadOnlySpan<byte> block, int texelIndex)
    {
        var r0 = (int)block[0];
        var r1 = (int)block[1];
        var code = ReadBc4Code(block, texelIndex);
        return InterpolateBc4(r0, r1, code, Bc4UnsignedMax, 0f);
    }

    private static float DecodeBc4Signed(ReadOnlySpan<byte> block, int texelIndex)
    {
        // Khronos Data Format Specification 1.3.1, section 19.2, leaves the comparison of -127 with -128 open.
        // Here -128 is clamped to -127 before the endpoints are compared.
        var r0 = Math.Max(Bc4SignedClamp, (int)(sbyte)block[0]);
        var r1 = Math.Max(Bc4SignedClamp, (int)(sbyte)block[1]);
        var code = ReadBc4Code(block, texelIndex);
        return InterpolateBc4(r0, r1, code, Bc4SignedMax, -1f);
    }

    private static uint ReadBc4Code(ReadOnlySpan<byte> block, int texelIndex)
    {
        var bits = ReadUInt32LE(block[2..])
            | ((ulong)ReadUInt16LE(block[6..]) << 32);
        return (uint)((bits >> (3 * texelIndex)) & Index3Mask);
    }

    private static float InterpolateBc4(int r0, int r1, uint code, int maxVal, float minResult)
    {
        if (code == 0)
        {
            return (float)((double)r0 / maxVal);
        }

        // UGG override: UGG7001
        // Why: BC4-BC5 palette indices are 3-bit codes (0..7) defined by Khronos DFS v1.3.1 section 19.1.
        if (code == 1)
        {
            return (float)((double)r1 / maxVal);
        }

        var k = (int)code;
        if (r0 > r1)
        {
            return (float)((double)(((8 - k) * r0) + ((k - 1) * r1)) / (7 * maxVal));
        }

        // UGG override: UGG7001
        // Why: in the 6-value BC4/BC5 ramp (r0 <= r1), codes 2..5 interpolate and codes 6..7 emit fixed extrema.
        if (k < 6)
        {
            return (float)((double)(((6 - k) * r0) + ((k - 1) * r1)) / (5 * maxVal));
        }

        // UGG override: UGG7001
        // Why: in the 6-value BC4/BC5 ramp, code 6 emits the minimum value and code 7 emits 1.0.
        return k == 6 ? minResult : 1f;
    }

    private static float4 DecodeBc7(ReadOnlySpan<byte> block, int texelIndex, bool srgb)
    {
        if (block[0] == 0)
        {
            return default;
        }

        var modeIndex = BitOperations.TrailingZeroCount((uint)block[0]);
        var mode = BlockCompressionTables.Bc7Modes[modeIndex];
        var raw = ReadUInt128LE(block);
        var pos = modeIndex + 1;
        var part = mode.PartitionBits != 0 ? (int)ReadBits(raw, ref pos, mode.PartitionBits) : 0;
        var rotation = mode.RotationBits != 0 ? (int)ReadBits(raw, ref pos, mode.RotationBits) : 0;
        var indexSel = mode.IndexSelectionBits != 0 ? (int)ReadBits(raw, ref pos, mode.IndexSelectionBits) : 0;

        Span<int> rEp = stackalloc int[Bc7MaxEndpoints];
        Span<int> gEp = stackalloc int[Bc7MaxEndpoints];
        Span<int> bEp = stackalloc int[Bc7MaxEndpoints];
        Span<int> aEp = stackalloc int[Bc7MaxEndpoints];
        ReadBc7Endpoints(raw, ref pos, in mode, rEp, gEp, bEp, aEp);

        var subset = GetBc7Subset(mode.Subsets, part, texelIndex);
        GetBc7Weights(raw, ref pos, in mode, part, indexSel, texelIndex, out var colorWeight, out var alphaWeight);
        var e0 = 2 * subset;
        var e1 = e0 + 1;
        var r = InterpolateInt(rEp[e0], rEp[e1], colorWeight);
        var g = InterpolateInt(gEp[e0], gEp[e1], colorWeight);
        var b = InterpolateInt(bEp[e0], bEp[e1], colorWeight);
        var a = InterpolateInt(aEp[e0], aEp[e1], alphaWeight);
        ApplyBc7Rotation(rotation, ref r, ref g, ref b, ref a);

        return srgb
            ? new float4 { x = SrgbToLinear(r), y = SrgbToLinear(g), z = SrgbToLinear(b), w = (float)((double)a / MaxSrgbIndex) }
            : new float4
            {
                x = (float)((double)r / MaxSrgbIndex),
                y = (float)((double)g / MaxSrgbIndex),
                z = (float)((double)b / MaxSrgbIndex),
                w = (float)((double)a / MaxSrgbIndex),
            };
    }

    private static void ReadBc7Endpoints(
        UInt128 raw,
        ref int pos,
        in BlockCompressionTables.Bc7ModeInfo mode,
        Span<int> rEp,
        Span<int> gEp,
        Span<int> bEp,
        Span<int> aEp)
    {
        var count = 2 * mode.Subsets;
        foreach (ref var r in rEp[..count])
        {
            r = (int)ReadBits(raw, ref pos, mode.ColorBits);
        }

        foreach (ref var g in gEp[..count])
        {
            g = (int)ReadBits(raw, ref pos, mode.ColorBits);
        }

        foreach (ref var b in bEp[..count])
        {
            b = (int)ReadBits(raw, ref pos, mode.ColorBits);
        }

        foreach (ref var a in aEp[..count])
        {
            a = mode.AlphaBits != 0 ? (int)ReadBits(raw, ref pos, mode.AlphaBits) : MaxSrgbIndex;
        }

        ApplyBc7PBits(raw, ref pos, in mode, count, rEp, gEp, bEp, aEp);
    }

    private static void ApplyBc7PBits(
        UInt128 raw,
        ref int pos,
        in BlockCompressionTables.Bc7ModeInfo mode,
        int count,
        Span<int> rEp,
        Span<int> gEp,
        Span<int> bEp,
        Span<int> aEp)
    {
        var hasColorP = mode.EndpointPBits != 0 || mode.SharedPBits != 0;
        var hasAlphaP = mode.AlphaBits != 0 && mode.EndpointPBits != 0;
        if (mode.EndpointPBits != 0)
        {
            for (var i = 0; i < count; i++)
            {
                var p = (int)ReadBits(raw, ref pos, 1);
                rEp[i] = (rEp[i] << 1) | p;
                gEp[i] = (gEp[i] << 1) | p;
                bEp[i] = (bEp[i] << 1) | p;
                if (hasAlphaP)
                {
                    aEp[i] = (aEp[i] << 1) | p;
                }
            }
        }
        else if (mode.SharedPBits != 0)
        {
            for (var s = 0; s < mode.Subsets; s++)
            {
                var p = (int)ReadBits(raw, ref pos, 1);
                // UGG override: UGG7001
                // Why: each BC7 subset always has exactly 2 endpoints.
                for (var e = 2 * s; e < (2 * s) + 2; e++)
                {
                    rEp[e] = (rEp[e] << 1) | p;
                    gEp[e] = (gEp[e] << 1) | p;
                    bEp[e] = (bEp[e] << 1) | p;
                }
            }
        }

        var colorTotalBits = mode.ColorBits + (hasColorP ? 1 : 0);
        var alphaTotalBits = mode.AlphaBits + (hasAlphaP ? 1 : 0);
        for (var i = 0; i < count; i++)
        {
            rEp[i] = ReplicateTo8Bits(rEp[i], colorTotalBits);
            gEp[i] = ReplicateTo8Bits(gEp[i], colorTotalBits);
            bEp[i] = ReplicateTo8Bits(bEp[i], colorTotalBits);
            if (mode.AlphaBits != 0)
            {
                aEp[i] = ReplicateTo8Bits(aEp[i], alphaTotalBits);
            }
        }
    }

    private static int ReplicateTo8Bits(int value, int totalBits)
    {
        var shiftLeft = BitsPerByte - totalBits;
        var shiftRight = (2 * totalBits) - BitsPerByte;
        return (int)(((uint)value << shiftLeft) | ((uint)value >> shiftRight));
    }

    private static int GetBc7Subset(int subsets, int part, int texelIndex)
    {
        // UGG override: UGG7001
        // Why: BC7 modes have 1, 2, or 3 subsets (Khronos DFS v1.3.1 Table 109).
        if (subsets == 1)
        {
            return 0;
        }

        // UGG override: UGG7001
        // Why: BC7 modes have 1, 2, or 3 subsets (Khronos DFS v1.3.1 Table 109).
        return subsets == 2
            ? BlockCompressionTables.Partition2[part][texelIndex]
            : BlockCompressionTables.Partition3[part][texelIndex];
    }

    private static void GetBc7Weights(
        UInt128 raw,
        ref int pos,
        in BlockCompressionTables.Bc7ModeInfo mode,
        int part,
        int indexSel,
        int texelIndex,
        out int colorWeight,
        out int alphaWeight)
    {
        var priIndex = ReadBc7Index(raw, ref pos, mode.Subsets, part, mode.PrimaryIndexBits, texelIndex);
        var secIndex = mode.SecondaryIndexBits != 0
            ? ReadBc7Index(raw, ref pos, mode.Subsets, part, mode.SecondaryIndexBits, texelIndex)
            : 0;
        // UGG override: UGG7001
        // Why: the BC7 mode 4 index selection bit selects primary (0) or secondary (1) indices for color.
        var useSecForColor = mode.IndexSelectionBits != 0 && indexSel == 1;
        var colorIndex = useSecForColor ? secIndex : priIndex;
        var colorBits = useSecForColor ? mode.SecondaryIndexBits : mode.PrimaryIndexBits;
        var useSecForAlpha = mode.SecondaryIndexBits != 0 && !useSecForColor;
        var alphaIndex = useSecForAlpha ? secIndex : priIndex;
        var alphaBits = useSecForAlpha ? mode.SecondaryIndexBits : mode.PrimaryIndexBits;
        colorWeight = GetWeight(colorBits, colorIndex);
        alphaWeight = GetWeight(alphaBits, alphaIndex);
    }

    private static int ReadBc7Index(UInt128 raw, ref int pos, int subsets, int part, int bits, int texelIndex)
    {
        var anchor1 = -1;
        var anchor2 = -1;
        // UGG override: UGG7001
        // Why: BC7 modes have 1, 2, or 3 subsets (Khronos DFS v1.3.1 Tables 116-118).
        if (subsets == 2)
        {
            anchor1 = BlockCompressionTables.Anchor2[part];
        }

        // UGG override: UGG7001
        // Why: BC7 modes have 1, 2, or 3 subsets (Khronos DFS v1.3.1 Tables 116-118).
        if (subsets == 3)
        {
            anchor1 = BlockCompressionTables.Anchor3Subset2[part];
            anchor2 = BlockCompressionTables.Anchor3Subset3[part];
        }

        var target = 0;
        for (var i = 0; i < BlockDimension * BlockDimension; i++)
        {
            var width = i == 0 || i == anchor1 || i == anchor2 ? bits - 1 : bits;
            var val = (int)ReadBits(raw, ref pos, width);
            if (i == texelIndex)
            {
                target = val;
            }
        }

        return target;
    }

    private static void ApplyBc7Rotation(int rotation, ref int r, ref int g, ref int b, ref int a)
    {
        // UGG override: UGG7001
        // Why: BC7 rotation codes 1, 2, and 3 swap alpha with R, G, or B respectively (Khronos DFS v1.3.1 Table 111).
        if (rotation == 1)
        {
            (a, r) = (r, a);
            return;
        }

        // UGG override: UGG7001
        // Why: BC7 rotation codes 1, 2, and 3 swap alpha with R, G, or B respectively (Khronos DFS v1.3.1 Table 111).
        if (rotation == 2)
        {
            (a, g) = (g, a);
            return;
        }

        // UGG override: UGG7001
        // Why: BC7 rotation codes 1, 2, and 3 swap alpha with R, G, or B respectively (Khronos DFS v1.3.1 Table 111).
        if (rotation == 3)
        {
            (a, b) = (b, a);
        }
    }

    private static float4 DecodeBc6h(ReadOnlySpan<byte> block, int texelIndex, bool signed)
    {
        var raw = ReadUInt128LE(block);
        var low2 = (int)(raw & Bc6hShortModeMask);
        // UGG override: UGG7001
        // Why: BC6H modes 0 and 1 use 2-bit mode IDs (< 2), while all other modes use 5-bit IDs (Khronos DFS v1.3.1 Table 121).
        var modeId = low2 < 2 ? low2 : (int)(raw & Bc6hReservedModeMask);
        var mode = BlockCompressionTables.Bc6hModes[modeId];
        if (!mode.Valid)
        {
            return new float4 { x = 0f, y = 0f, z = 0f, w = 1f };
        }

        Span<int> ep = stackalloc int[Bc6hEndpointCountMax];
        DecodeBc6hEndpoints(raw, in mode, signed, ep);
        var part = mode.OneSubset ? 0 : (int)((raw >> BcTwoSubsetPartitionShift) & Bc6hReservedModeMask);
        var subset = mode.OneSubset ? 0 : BlockCompressionTables.Partition2[part][texelIndex];
        var weight = ReadBc6hWeight(raw, mode.OneSubset, part, texelIndex);
        var base0 = subset * 6;
        var base1 = base0 + 3;
        return new float4
        {
            x = FinishBc6h(InterpolateInt(ep[base0], ep[base1], weight), signed),
            y = FinishBc6h(InterpolateInt(ep[base0 + 1], ep[base1 + 1], weight), signed),
            z = FinishBc6h(InterpolateInt(ep[base0 + 2], ep[base1 + 2], weight), signed),
            w = 1f,
        };
    }

    private static void DecodeBc6hEndpoints(
        UInt128 raw,
        in BlockCompressionTables.Bc6hModeInfo mode,
        bool signed,
        Span<int> ep)
    {
        foreach (var run in mode.Runs)
        {
            var field = (int)(run >> 24);
            var dst = (int)((run >> 16) & ByteMask);
            var src = (int)((run >> 8) & ByteMask);
            var len = (int)(run & ByteMask);
            var mask = ((UInt128)1 << len) - 1;
            ep[field] |= (int)((raw >> src) & mask) << dst;
        }

        var epBits = mode.EndpointBits;
        var epCount = mode.OneSubset ? 2 : 4;
        Span<int> deltaBits = [mode.DeltaBitsR, mode.DeltaBitsG, mode.DeltaBitsB];
        if (signed)
        {
            // UGG override: UGG7001
            // Why: BC6H endpoints have 3 color channels (R, G, B).
            foreach (ref var channel in ep[..3])
            {
                channel = SignExtend(channel, epBits);
            }
        }

        var wrapMask = (1 << epBits) - 1;
        for (var e = 1; e < epCount; e++)
        {
            // UGG override: UGG7001
            // Why: BC6H endpoints have 3 color channels (R, G, B).
            for (var c = 0; c < 3; c++)
            {
                var idx = (e * 3) + c;
                if (signed || mode.Transformed)
                {
                    ep[idx] = SignExtend(ep[idx], deltaBits[c]);
                }

                if (mode.Transformed)
                {
                    ep[idx] = (ep[c] + ep[idx]) & wrapMask;
                    if (signed)
                    {
                        ep[idx] = SignExtend(ep[idx], epBits);
                    }
                }
            }
        }

        // UGG override: UGG7001
        // Why: BC6H endpoints have 3 color channels (R, G, B) per endpoint.
        foreach (ref var value in ep[..(epCount * 3)])
        {
            value = UnquantizeBc6h(value, epBits, signed);
        }
    }

    private static int UnquantizeBc6h(int value, int epBits, bool signed)
    {
        if (!signed)
        {
            // UGG override: UGG7001
            // Why: unsigned BC6H endpoints with 15 or more bits need no unquantization (Khronos DFS v1.3.1 section 20.2.3).
            if (epBits >= 15)
            {
                return value;
            }

            if (value == 0)
            {
                return 0;
            }

            return value == ((1 << epBits) - 1)
                ? Bc6hUnsignedUnqMax
                : ((value << Bc6hUnqShift) + Bc6hUnqBias) >> (epBits - 1);
        }

        // UGG override: UGG7001
        // Why: signed BC6H endpoints with 16 or more bits need no unquantization (Khronos DFS v1.3.1 section 20.2.3).
        if (epBits >= 16)
        {
            return value;
        }

        var neg = value < 0;
        var mag = neg ? -value : value;
        // UGG override: UGG7001
        // Why: signed BC6H maximum magnitude maps directly to Bc6hSignedUnqMax (Khronos DFS v1.3.1 section 20.2.3).
        var unq = mag == 0
            ? 0
            : mag >= ((1 << (epBits - 1)) - 1)
                ? Bc6hSignedUnqMax
                : ((mag << Bc6hUnqShift) + Bc6hUnqBias) >> (epBits - 1);
        return neg ? -unq : unq;
    }

    private static int ReadBc6hWeight(UInt128 raw, bool oneSubset, int part, int texelIndex)
    {
        int offset;
        int bits;
        if (oneSubset)
        {
            offset = texelIndex == 0 ? BcOneSubsetIndexStart : BcOneSubsetIndexStart + (4 * texelIndex) - 1;
            bits = texelIndex == 0 ? 3 : 4;
            var idx4 = (int)((raw >> offset) & (((UInt128)1 << bits) - 1));
            return BlockCompressionTables.Weights4[idx4];
        }

        var anchor = BlockCompressionTables.Anchor2[part];
        if (texelIndex == 0)
        {
            offset = BcTwoSubsetIndexStart;
            bits = 2;
        }
        else if (texelIndex <= anchor)
        {
            offset = BcTwoSubsetIndexStart + (3 * texelIndex) - 1;
            bits = texelIndex == anchor ? 2 : 3;
        }
        else
        {
            offset = BcTwoSubsetIndexStart + (3 * texelIndex) - 2;
            bits = 3;
        }

        var idx3 = (int)((raw >> offset) & (((UInt128)1 << bits) - 1));
        return BlockCompressionTables.Weights3[idx3];
    }

    private static float FinishBc6h(int interpolated, bool signed)
    {
        ushort halfBits;
        if (signed)
        {
            halfBits = interpolated < 0
                ? (ushort)((((-interpolated) * Bc6hFinishScale) >> Bc6hSignedFinishShift) | Bc6hSignBit16)
                : (ushort)((interpolated * Bc6hFinishScale) >> Bc6hSignedFinishShift);
        }
        else
        {
            halfBits = (ushort)((interpolated * Bc6hFinishScale) >> Bc6hUnsignedFinishShift);
        }

        return (float)BitConverter.UInt16BitsToHalf(halfBits);
    }

    private static int InterpolateInt(int e0, int e1, int weight) =>
        (((64 - weight) * e0) + (weight * e1) + BcInterpBias) >> BcInterpShift;

    private static int GetWeight(int bits, int index)
    {
        // UGG override: UGG7001
        // Why: BC7 and BC6H interpolation weights use 2-, 3-, or 4-bit indices (Khronos DFS v1.3.1 Table 119).
        if (bits == 2)
        {
            return BlockCompressionTables.Weights2[index];
        }

        // UGG override: UGG7001
        // Why: BC7 and BC6H interpolation weights use 2-, 3-, or 4-bit indices (Khronos DFS v1.3.1 Table 119).
        return bits == 3
            ? BlockCompressionTables.Weights3[index]
            : BlockCompressionTables.Weights4[index];
    }

    private static int SignExtend(int value, int bits)
    {
        var shift = 32 - bits;
        return (value << shift) >> shift;
    }

    private static UInt128 ReadUInt128LE(ReadOnlySpan<byte> block)
    {
        var lo = ReadUInt64LE(block);
        var hi = ReadUInt64LE(block[BlockBytesSmall..]);
        return lo | ((UInt128)hi << 64);
    }

    private static ushort ReadUInt16LE(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < sizeof(ushort))
        {
            throw new ArgumentException("Compressed block is shorter than expected.", nameof(bytes));
        }

        return (ushort)(bytes[0] | (bytes[1] << 8));
    }

    private static uint ReadUInt32LE(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < sizeof(uint))
        {
            throw new ArgumentException("Compressed block is shorter than expected.", nameof(bytes));
        }

        return bytes[0] | ((uint)bytes[1] << 8) | ((uint)bytes[2] << 16) | ((uint)bytes[3] << 24);
    }

    private static ulong ReadUInt64LE(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < sizeof(ulong))
        {
            throw new ArgumentException("Compressed block is shorter than expected.", nameof(bytes));
        }

        return ReadUInt32LE(bytes) | ((ulong)ReadUInt32LE(bytes[sizeof(uint)..]) << 32);
    }

    private static uint ReadBits(UInt128 value, ref int pos, int count)
    {
        var result = (uint)((value >> pos) & (((UInt128)1 << count) - 1));
        pos += count;
        return result;
    }
}
