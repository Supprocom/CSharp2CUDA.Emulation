using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Lookup tables from the Khronos Data Format Specification v1.3.1 (sections 20.1 and 20.2)
/// and the 256-entry IEC 61966-2-1 sRGB-to-linear table from texture/srgb.txt.
/// </summary>
internal static class BlockCompressionTables
{
    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct Bc7ModeInfo(
        byte Subsets,
        byte PartitionBits,
        byte RotationBits,
        byte IndexSelectionBits,
        byte ColorBits,
        byte AlphaBits,
        byte EndpointPBits,
        byte SharedPBits,
        byte PrimaryIndexBits,
        byte SecondaryIndexBits);

    internal readonly record struct Bc6hModeInfo(
        bool Valid,
        bool Transformed,
        bool OneSubset,
        byte EndpointBits,
        byte DeltaBitsR,
        byte DeltaBitsG,
        byte DeltaBitsB,
        uint[] Runs);

    // DFS v1.3.1 Table 119: 6-bit interpolation weights for 2-, 3-, and 4-bit indices.

    // UGG override: UGG7001
    // Why: BC7 and BC6H 2-bit interpolation weights from Khronos DFS v1.3.1 Table 119.
    public static readonly byte[] Weights2 = [0, 21, 43, 64];
    // UGG override: UGG7001
    // Why: BC7 and BC6H 3-bit interpolation weights from Khronos DFS v1.3.1 Table 119.
    public static readonly byte[] Weights3 = [0, 9, 18, 27, 37, 46, 55, 64];
    // UGG override: UGG7001
    // Why: BC7 and BC6H 4-bit interpolation weights from Khronos DFS v1.3.1 Table 119.
    public static readonly byte[] Weights4 = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

    // DFS v1.3.1 Table 109: mode-dependent BC7 parameters.
    public static readonly Bc7ModeInfo[] Bc7Modes =
    [
        new(3, 4, 0, 0, 4, 0, 1, 0, 3, 0),
        new(2, 6, 0, 0, 6, 0, 0, 1, 3, 0),
        new(3, 6, 0, 0, 5, 0, 0, 0, 2, 0),
        new(2, 6, 0, 0, 7, 0, 1, 0, 2, 0),
        new(1, 0, 2, 1, 5, 6, 0, 0, 2, 3),
        new(1, 0, 2, 0, 7, 8, 0, 0, 2, 2),
        new(1, 0, 0, 0, 7, 7, 1, 0, 4, 0),
        new(2, 6, 0, 0, 5, 5, 1, 0, 2, 0),
    ];

    // DFS v1.3.1 Table 118: anchor index for subset 1 of 2-subset partitioning (BC7 and BC6H).

    // UGG override: UGG7001
    // Why: 2-subset anchor indices for BC7 and BC6H from Khronos DFS v1.3.1 Table 118.
    public static readonly byte[] Anchor2 =
    [
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
        15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
        15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
        6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
    ];

    // DFS v1.3.1 Table 116: anchor index for subset 1 of 3-subset partitioning.

    // UGG override: UGG7001
    // Why: 3-subset anchor indices for subset 1 in BC7 from Khronos DFS v1.3.1 Table 116.
    public static readonly byte[] Anchor3Subset2 =
    [
        3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3,
        3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
        8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15,
        3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
    ];

    // DFS v1.3.1 Table 117: anchor index for subset 2 of 3-subset partitioning.

    // UGG override: UGG7001
    // Why: 3-subset anchor indices for subset 2 in BC7 from Khronos DFS v1.3.1 Table 117.
    public static readonly byte[] Anchor3Subset3 =
    [
        15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8,
        15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
        15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8,
        15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
    ];

    // DFS v1.3.1 Table 114: 2-subset partition table (64 patterns x 16 texels).
    public static readonly byte[][] Partition2 =
    [
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1],
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1],
        [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
        [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1],
        [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        [0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
        [0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1],
        [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1],
        [0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1],
    ];

    // DFS v1.3.1 Table 115: 3-subset partition table (64 patterns x 16 texels).
    public static readonly byte[][] Partition3 =
    [
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2],
        [0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 2, 1],
        [0, 0, 0, 0, 2, 0, 0, 1, 2, 2, 1, 1, 2, 2, 1, 1],
        [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2],
        [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2],
        [0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2],
        [0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2, 0, 1, 1, 2],
        [0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2],
        [0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 2],
        [0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0, 2, 2, 2, 0],
        [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 2],
        [0, 1, 1, 1, 0, 0, 1, 1, 2, 0, 0, 1, 2, 2, 0, 0],
        [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
        [0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 1],
        [0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 2],
        [0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 1, 2, 2, 2, 1],
        [0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2],
        [0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 1, 0, 2, 2, 1, 0],
        [0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 2, 0, 0, 1, 2, 1, 1, 2, 2, 2, 2, 2, 2],
        [0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0, 1, 2, 2, 1, 1, 2, 2, 1],
        [0, 0, 2, 2, 1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 2, 2],
        [0, 1, 1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 2, 2, 2],
        [0, 0, 1, 1, 0, 1, 2, 2, 0, 1, 2, 2, 0, 0, 1, 1],
        [0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 1, 1, 2, 2, 2, 1],
        [0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 2, 2, 2],
        [0, 2, 2, 2, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 2],
        [0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0],
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
        [0, 1, 2, 0, 2, 0, 1, 2, 1, 2, 0, 1, 0, 1, 2, 0],
        [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 0, 0, 1, 1],
        [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1],
        [0, 0, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2, 1, 1, 2, 2],
        [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 1],
        [0, 2, 2, 0, 1, 2, 2, 1, 0, 2, 2, 0, 1, 2, 2, 1],
        [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1],
        [0, 0, 0, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1],
        [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2],
        [0, 2, 2, 2, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 1],
        [0, 0, 0, 2, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 1, 2],
        [0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2],
        [0, 2, 2, 2, 0, 1, 1, 1, 0, 1, 1, 1, 0, 2, 2, 2],
        [0, 0, 0, 2, 1, 1, 1, 2, 1, 1, 1, 2, 0, 0, 0, 2],
        [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2, 2, 1, 1, 2],
        [0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 0, 2, 2, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2],
        [0, 0, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 2, 2],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1, 2],
        [0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
        [0, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 1, 2, 2, 2],
        [0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        [0, 1, 1, 1, 2, 0, 1, 1, 2, 2, 0, 1, 2, 2, 2, 0],
    ];

    // DFS v1.3.1 Tables 122-124: packed bit runs (field << 24 | dstBit << 16 | srcBit << 8 | length).

    // UGG override: UGG7001
    // Why: packed BC6H mode 0 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns0 =
    [
        0x07040201u, 0x08040301u, 0x0B040401u, 0x0000050Au, 0x01000F0Au, 0x0200190Au,
        0x03002305u, 0x0A042801u, 0x07002904u, 0x04002D05u, 0x0B003201u, 0x0A003304u,
        0x05003705u, 0x0B013C01u, 0x08003D04u, 0x06004105u, 0x0B024601u, 0x09004705u,
        0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 1 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns1 =
    [
        0x07050201u, 0x0A040302u, 0x00000507u, 0x0B000C02u, 0x08040E01u, 0x01000F07u,
        0x08051601u, 0x0B021701u, 0x07041801u, 0x02001907u, 0x0B032001u, 0x0B052101u,
        0x0B042201u, 0x03002306u, 0x07002904u, 0x04002D06u, 0x0A003304u, 0x05003706u,
        0x08003D04u, 0x06004106u, 0x09004706u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 2 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns2 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x03002305u, 0x000A2801u, 0x07002904u,
        0x04002D04u, 0x010A3101u, 0x0B003201u, 0x0A003304u, 0x05003704u, 0x020A3B01u,
        0x0B013C01u, 0x08003D04u, 0x06004105u, 0x0B024601u, 0x09004705u, 0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 3 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns3 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x0300230Au, 0x04002D0Au, 0x0500370Au,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 6 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns6 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x03002304u, 0x000A2701u, 0x0A042801u,
        0x07002904u, 0x04002D05u, 0x010A3201u, 0x0A003304u, 0x05003704u, 0x020A3B01u,
        0x0B013C01u, 0x08003D04u, 0x06004104u, 0x0B004501u, 0x0B024601u, 0x09004704u,
        0x07044B01u, 0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 7 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns7 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x03002309u, 0x000A2C01u, 0x04002D09u,
        0x010A3601u, 0x05003709u, 0x020A4001u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 10 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns10 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x03002304u, 0x000A2701u, 0x08042801u,
        0x07002904u, 0x04002D04u, 0x010A3101u, 0x0B003201u, 0x0A003304u, 0x05003705u,
        0x020A3C01u, 0x08003D04u, 0x06004104u, 0x0B014502u, 0x09004704u, 0x0B044B01u,
        0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 11 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns11 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x03002308u, 0x000B2B01u, 0x000A2C01u,
        0x04002D08u, 0x010B3501u, 0x010A3601u, 0x05003708u, 0x020B3F01u, 0x020A4001u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 14 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns14 =
    [
        0x00000509u, 0x08040E01u, 0x01000F09u, 0x07041801u, 0x02001909u, 0x0B042201u,
        0x03002305u, 0x0A042801u, 0x07002904u, 0x04002D05u, 0x0B003201u, 0x0A003304u,
        0x05003705u, 0x0B013C01u, 0x08003D04u, 0x06004105u, 0x0B024601u, 0x09004705u,
        0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 15 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns15 =
    [
        0x0000050Au, 0x01000F0Au, 0x0200190Au, 0x03002304u, 0x000F2701u, 0x000E2801u,
        0x000D2901u, 0x000C2A01u, 0x000B2B01u, 0x000A2C01u, 0x04002D04u, 0x010F3101u,
        0x010E3201u, 0x010D3301u, 0x010C3401u, 0x010B3501u, 0x010A3601u, 0x05003704u,
        0x020F3B01u, 0x020E3C01u, 0x020D3D01u, 0x020C3E01u, 0x020B3F01u, 0x020A4001u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 18 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns18 =
    [
        0x00000508u, 0x0A040D01u, 0x08040E01u, 0x01000F08u, 0x0B021701u, 0x07041801u,
        0x02001908u, 0x0B032102u, 0x03002306u, 0x07002904u, 0x04002D05u, 0x0B003201u,
        0x0A003304u, 0x05003705u, 0x0B013C01u, 0x08003D04u, 0x06004106u, 0x09004706u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 22 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns22 =
    [
        0x00000508u, 0x0B000D01u, 0x08040E01u, 0x01000F08u, 0x07051701u, 0x07041801u,
        0x02001908u, 0x0A052101u, 0x0B042201u, 0x03002305u, 0x0A042801u, 0x07002904u,
        0x04002D06u, 0x0A003304u, 0x05003705u, 0x0B013C01u, 0x08003D04u, 0x06004105u,
        0x0B024601u, 0x09004705u, 0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 26 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns26 =
    [
        0x00000508u, 0x0B010D01u, 0x08040E01u, 0x01000F08u, 0x08051701u, 0x07041801u,
        0x02001908u, 0x0B052101u, 0x0B042201u, 0x03002305u, 0x0A042801u, 0x07002904u,
        0x04002D05u, 0x0B003201u, 0x0A003304u, 0x05003706u, 0x08003D04u, 0x06004105u,
        0x0B024601u, 0x09004705u, 0x0B034C01u,
    ];
    // UGG override: UGG7001
    // Why: packed BC6H mode 30 bit-field runs from Khronos DFS v1.3.1 Tables 122-124.
    private static readonly uint[] Bc6hRuns30 =
    [
        0x00000506u, 0x0A040B01u, 0x0B000C02u, 0x08040E01u, 0x01000F06u, 0x07051501u,
        0x08051601u, 0x0B021701u, 0x07041801u, 0x02001906u, 0x0A051F01u, 0x0B032001u,
        0x0B052101u, 0x0B042201u, 0x03002306u, 0x07002904u, 0x04002D06u, 0x0A003304u,
        0x05003706u, 0x08003D04u, 0x06004106u, 0x09004706u,
    ];

    // DFS v1.3.1 Table 121: BC6H mode metadata indexed by 5-bit mode number (0 and 1 match low 2 bits).
    public static readonly Bc6hModeInfo[] Bc6hModes =
    [
        new(true, true, false, 10, 5, 5, 5, Bc6hRuns0),
        new(true, true, false, 7, 6, 6, 6, Bc6hRuns1),
        new(true, true, false, 11, 5, 4, 4, Bc6hRuns2),
        new(true, false, true, 10, 10, 10, 10, Bc6hRuns3),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, true, false, 11, 4, 5, 4, Bc6hRuns6),
        new(true, true, true, 11, 9, 9, 9, Bc6hRuns7),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, true, false, 11, 4, 4, 5, Bc6hRuns10),
        new(true, true, true, 12, 8, 8, 8, Bc6hRuns11),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, true, false, 9, 5, 5, 5, Bc6hRuns14),
        new(true, true, true, 16, 4, 4, 4, Bc6hRuns15),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, true, false, 8, 6, 5, 5, Bc6hRuns18),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, true, false, 8, 5, 6, 5, Bc6hRuns22),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, true, false, 8, 5, 5, 6, Bc6hRuns26),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(false, false, false, 0, 0, 0, 0, []),
        new(true, false, false, 6, 6, 6, 6, Bc6hRuns30),
        new(false, false, false, 0, 0, 0, 0, []),
    ];

    // IEC 61966-2-1 sRGB-to-linear IEEE 754 binary32 bit patterns (from texture/srgb.txt).

    // UGG override: UGG7001
    // Why: 256-entry IEC 61966-2-1 sRGB-to-linear lookup table from texture/srgb.txt.
    public static readonly uint[] SrgbTableBits =
    [
        0x00000000u, 0x399F22B4u, 0x3A1F22B4u, 0x3A6EB40Eu, 0x3A9F22B4u, 0x3AC6EB61u, 0x3AEEB40Eu, 0x3B0B3E5Du,
        0x3B1F22B4u, 0x3B33070Au, 0x3B46EB61u, 0x3B5B518Eu, 0x3B70F18Fu, 0x3B83E1C6u, 0x3B8FE616u, 0x3B9C87FDu,
        0x3BA9C9B6u, 0x3BB7AD6Fu, 0x3BC6354Au, 0x3BD56360u, 0x3BE539C1u, 0x3BF5BA71u, 0x3C0373B6u, 0x3C0C6153u,
        0x3C15A705u, 0x3C1F45BEu, 0x3C293E6Bu, 0x3C3391F7u, 0x3C3E4149u, 0x3C494D44u, 0x3C54B6C9u, 0x3C607EB4u,
        0x3C6CA5DFu, 0x3C792D22u, 0x3C830AA9u, 0x3C89AF9Fu, 0x3C9085DCu, 0x3C978DC6u, 0x3C9EC7C2u, 0x3CA63433u,
        0x3CADD37Du, 0x3CB5A602u, 0x3CBDAC21u, 0x3CC5E63Au, 0x3CCE54ACu, 0x3CD6F7D5u, 0x3CDFD010u, 0x3CE8DDBAu,
        0x3CF2212Du, 0x3CFB9AC3u, 0x3D02A56Au, 0x3D0798DDu, 0x3D0CA7E6u, 0x3D11D2AFu, 0x3D171964u, 0x3D1C7C30u,
        0x3D21FB3Cu, 0x3D2796B2u, 0x3D2D4EBBu, 0x3D332381u, 0x3D39152Bu, 0x3D3F23E4u, 0x3D454FD2u, 0x3D4B991Du,
        0x3D51FFECu, 0x3D588468u, 0x3D5F26B6u, 0x3D65E6FDu, 0x3D6CC563u, 0x3D73C20Eu, 0x3D7ADD24u, 0x3D810B65u,
        0x3D84B793u, 0x3D88732Eu, 0x3D8C3E48u, 0x3D9018F4u, 0x3D940344u, 0x3D97FD49u, 0x3D9C0715u, 0x3DA020BAu,
        0x3DA44A4Au, 0x3DA883D6u, 0x3DACCD6Fu, 0x3DB12727u, 0x3DB5910Fu, 0x3DBA0B38u, 0x3DBE95B3u, 0x3DC33090u,
        0x3DC7DBE0u, 0x3DCC97B4u, 0x3DD1641Du, 0x3DD6412Bu, 0x3DDB2EEEu, 0x3DE02D76u, 0x3DE53CD4u, 0x3DEA5D18u,
        0x3DEF8E51u, 0x3DF4D090u, 0x3DFA23E5u, 0x3DFF885Eu, 0x3E027F06u, 0x3E05427Fu, 0x3E080EA2u, 0x3E0AE377u,
        0x3E0DC104u, 0x3E10A753u, 0x3E13966Au, 0x3E168E51u, 0x3E198F0Fu, 0x3E1C98ACu, 0x3E1FAB30u, 0x3E22C6A1u,
        0x3E25EB07u, 0x3E29186Au, 0x3E2C4ED0u, 0x3E2F8E42u, 0x3E32D6C5u, 0x3E362862u, 0x3E39831Fu, 0x3E3CE703u,
        0x3E405417u, 0x3E43CA60u, 0x3E4749E6u, 0x3E4AD2AFu, 0x3E4E64C3u, 0x3E520029u, 0x3E55A4E7u, 0x3E595305u,
        0x3E5D0A89u, 0x3E60CB7Au, 0x3E6495DFu, 0x3E6869BEu, 0x3E6C471Fu, 0x3E702E07u, 0x3E741E7Eu, 0x3E78188Bu,
        0x3E7C1C33u, 0x3E8014BFu, 0x3E822039u, 0x3E84308Bu, 0x3E8645B8u, 0x3E885FC3u, 0x3E8A7EB0u, 0x3E8CA281u,
        0x3E8ECB3Bu, 0x3E90F8DFu, 0x3E932B72u, 0x3E9562F6u, 0x3E979F6Fu, 0x3E99E0E0u, 0x3E9C274Cu, 0x3E9E72B6u,
        0x3EA0C321u, 0x3EA31890u, 0x3EA57307u, 0x3EA7D288u, 0x3EAA3716u, 0x3EACA0B6u, 0x3EAF0F68u, 0x3EB18332u,
        0x3EB3FC15u, 0x3EB67A14u, 0x3EB8FD34u, 0x3EBB8576u, 0x3EBE12DEu, 0x3EC0A56Eu, 0x3EC33D2Au, 0x3EC5DA14u,
        0x3EC87C30u, 0x3ECB2380u, 0x3ECDD008u, 0x3ED081CAu, 0x3ED338C9u, 0x3ED5F508u, 0x3ED8B68Au, 0x3EDB7D52u,
        0x3EDE4963u, 0x3EE11ABFu, 0x3EE3F169u, 0x3EE6CD65u, 0x3EE9AEB5u, 0x3EEC955Bu, 0x3EEF815Cu, 0x3EF272B8u,
        0x3EF56974u, 0x3EF86593u, 0x3EFB6716u, 0x3EFE6E00u, 0x3F00BD2Bu, 0x3F02460Cu, 0x3F03D1A5u, 0x3F055FF7u,
        0x3F06F104u, 0x3F0884CDu, 0x3F0A1B54u, 0x3F0BB499u, 0x3F0D509Fu, 0x3F0EEF65u, 0x3F1090EFu, 0x3F12353Du,
        0x3F13DC50u, 0x3F15862Au, 0x3F1732CCu, 0x3F18E237u, 0x3F1A946Eu, 0x3F1C4970u, 0x3F1E0140u, 0x3F1FBBDEu,
        0x3F21794Du, 0x3F23398Cu, 0x3F24FC9Fu, 0x3F26C285u, 0x3F288B41u, 0x3F2A56D2u, 0x3F2C253Cu, 0x3F2DF67Fu,
        0x3F2FCA9Cu, 0x3F31A194u, 0x3F337B6Au, 0x3F35581Du, 0x3F3737B0u, 0x3F391A24u, 0x3F3AFF7Au, 0x3F3CE7B2u,
        0x3F3ED2CFu, 0x3F40C0D2u, 0x3F42B1BCu, 0x3F44A58Eu, 0x3F469C49u, 0x3F4895EFu, 0x3F4A9280u, 0x3F4C91FFu,
        0x3F4E946Cu, 0x3F5099C9u, 0x3F52A216u, 0x3F54AD56u, 0x3F56BB88u, 0x3F58CCAFu, 0x3F5AE0CCu, 0x3F5CF7DFu,
        0x3F5F11EAu, 0x3F612EEFu, 0x3F634EEEu, 0x3F6571E9u, 0x3F6797E0u, 0x3F69C0D5u, 0x3F6BECCAu, 0x3F6E1BBFu,
        0x3F704DB5u, 0x3F7282AEu, 0x3F74BAABu, 0x3F76F5AEu, 0x3F7933B6u, 0x3F7B74C6u, 0x3F7DB8DEu, 0x3F800000u,
    ];
}
