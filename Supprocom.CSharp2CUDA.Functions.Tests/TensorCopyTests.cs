using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

/// <summary>
/// Tile copies through a <see cref="CUtensorMap"/>. The expected bytes are written out from the PTX ISA document,
/// "Tensors". Every load also checks the bytes counted on its barrier: it expects them before the copy, so that
/// any other count leaves the phase open.
/// </summary>
public sealed class TensorCopyTests
{
    private const byte Untouched = 0xAA;
    private const int SharedBytes = 8192;
    private const int GlobalBytes = 4096;
    private const nuint PatternAlignment = 1024;

    // 16 U4 of values 0..15, and 16 U6 of values 0..15, packed without gaps.
    private const string U4Group = "1032547698BADCFE";
    private const string U6Group = "40200C44611C48A22C4CE33C";

    [Fact]
    public unsafe void EverySharedVariableStartsWhereASwizzlePatternStarts()
    {
        var starts = new nuint[3];
        CudaCalls.launch(new dim3(1), new dim3(1), sharedBytes: 64, () =>
        {
            starts[0] = (nuint)Unsafe.AsPointer(ref CudaCalls.shared<byte>("one"));
            starts[1] = (nuint)Unsafe.AsPointer(ref CudaCalls.sharedArray<int>("many", 5)[0]);
            starts[2] = (nuint)Unsafe.AsPointer(ref CudaCalls.sharedDynamic<double>()[0]);
        });

        Assert.All(starts, start => Assert.Equal((nuint)0, start % PatternAlignment));
    }

    // Each group of eight digits is one 128-byte line: which 16-byte cell of the line each place holds.
    [Theory]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B, 0, 16, "01234567 10325476 01234567 10325476", false)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B, 128, 32, "10325476 01234567", false)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B, 0, 16, "01234567 10325476 23016745 32107654", false)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B, 128, 64, "10325476 23016745", false)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, 0, 16, "01234567 10325476 23016745 32107654 45670123 54761032 67452301 76543210", false)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B, 0, 16, "01234567 23016745 45670123 67452301", false)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B, 0, 16, "01234567 23016745 45670123 67452301", true)]
    [InlineData(CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B, 0, 16, "01234567 45670123 01234567 45670123", false)]
    public unsafe void SwizzleGoesByTheLineOfTheSharedAddress(
        CUtensorMapSwizzle swizzle,
        int offset,
        int width,
        string lines,
        bool flipsOddLines)
    {
        var places = lines.Replace(" ", string.Empty, StringComparison.Ordinal);
        var global = (ulong*)AllocateGlobal(0);
        try
        {
            var expected = new ulong[places.Length * 2];
            for (var place = 0; place < places.Length; place++)
            {
                var line = place / 8;
                var cell = (line * 8) + (places[place] - '0');
                var flip = flipsOddLines && line % 2 != 0 ? 1 : 0;
                expected[place * 2] = (ulong)((cell * 2) + flip);
                expected[(place * 2) + 1] = (ulong)((cell * 2) + 1 - flip);
            }

            for (var i = 0; i < expected.Length; i++)
            {
                global[i] = (ulong)i;
            }

            var bytes = places.Length * 16;
            uint[] box = [(uint)(width / 8), (uint)(bytes / width)];
            var map = Encode(
                global,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64,
                [box[0], box[1]],
                [(ulong)width],
                box,
                [1, 1],
                swizzle: swizzle);
            var shared = Load(map, [0, 0], offset, (uint)bytes, bytes);

            Assert.Equal(expected, MemoryMarshal.Cast<byte, ulong>(shared).ToArray());
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Theory]
    [InlineData(2, 0, new[] { 2, 3, 4, 5, 202, 203, 204, 205, 402, 403, 404, 405 })]
    [InlineData(3, 0, new[] { 2, 3, 4, 5, 302, 303, 304, 305 })]
    [InlineData(2, 8, new[] { 802, 803, 804, 805, 1002, 1003, 1004, 1005, 0, 0, 0, 0 })]
    [InlineData(3, 10, new[] { 1002, 1003, 1004, 1005, 0, 0, 0, 0 })]
    public unsafe void ElementStrideLoadsTheBoxDividedByTheStride(uint stride, int c1, int[] expected)
    {
        var global = AllocateGrid();
        try
        {
            // Without interleave the first element stride is ignored.
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32, [8, 12], [32], [4, 5], [7, stride]);
            var bytes = expected.Length * sizeof(int);
            var shared = Load(map, [2, c1], 0, (uint)bytes, bytes + 16);

            Assert.Equal(expected, MemoryMarshal.Cast<byte, int>(shared.AsSpan(0, bytes)).ToArray());
            Assert.All(shared[bytes..], value => Assert.Equal(Untouched, value));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void ElementStrideStoresTheBoxDividedByTheStride()
    {
        var global = AllocateGrid();
        try
        {
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32, [8, 12], [32], [4, 5], [1, 2]);
            var source = new int[20];
            for (var i = 0; i < source.Length; i++)
            {
                source[i] = 900 + i;
            }

            Store(map, [0, 0], MemoryMarshal.AsBytes(source.AsSpan()).ToArray());

            Assert.Equal(900, global[0]);
            Assert.Equal(100, global[8]);
            Assert.Equal(904, global[16]);
            Assert.Equal(911, global[35]);
            Assert.Equal(600, global[48]);
            Assert.Equal(800, global[64]);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void Interleave32BPadsTheLastSliceAndSwizzlesByLine()
    {
        var global = (uint*)AllocateGlobal(0);
        try
        {
            var expected = new uint[64];
            for (var w = 0; w < 4; w++)
            {
                for (var c = 0; c < 12; c++)
                {
                    global[(w * 16) + c] = (uint)((100 * w) + c);
                }

                for (var k = 0; k < 8; k++)
                {
                    // Channels 0..7, then in the odd line the zeros of channels 12..15 before channels 8..11.
                    expected[(w * 8) + k] = (uint)((100 * w) + k);
                    expected[32 + (w * 8) + k] = k < 4 ? 0u : (uint)((100 * w) + 4 + k);
                }
            }

            var map = Encode(
                global,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT32,
                [12, 4, 1],
                [64, 256],
                [12, 4, 1],
                [1, 1, 1],
                CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B,
                CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B);
            var shared = Load(map, [0, 0, 0], 0, 256, 256);

            Assert.Equal(expected, MemoryMarshal.Cast<byte, uint>(shared).ToArray());
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Theory]
    [InlineData(0, "1032547698BADCFE1032547698BADCFE")]
    [InlineData(1, "21436587A9CBED0F21436587A9CBED0F")]
    [InlineData(48, "1032547698BADCFE0000000000000000")]
    public unsafe void U4Align8BLoadsPackedElements(int c0, string expected)
    {
        var global = AllocateGlobal(0);
        try
        {
            Repeat(U4Group, 4).CopyTo(new Span<byte>(global, GlobalBytes));
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, [64], [], [32], [1]);
            var shared = Load(map, [c0], 0, 16, 32);

            Assert.Equal(expected + Convert.ToHexString(Repeat("AA", 16)), Convert.ToHexString(shared));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void U4Align8BStoresPackedElements()
    {
        var global = AllocateGlobal(0xFF);
        try
        {
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, [64], [], [32], [1]);

            Store(map, [1], Repeat(U4Group, 2));

            Assert.Equal("0F21436587A9CBED0F21436587A9CBEDFFFF", Convert.ToHexString(new ReadOnlySpan<byte>(global, 18)));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Theory]
    [InlineData(CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, U4Group, "AAAAAAAAAAAAAAAA")]
    [InlineData(CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, U6Group, "AAAAAAAA")]
    public unsafe void Align16BTypesLoadEachGroupAndLeaveTheGap(CUtensorMapDataType dataType, string group, string gap)
    {
        var global = AllocateGlobal(0);
        try
        {
            Repeat(group, 8).CopyTo(new Span<byte>(global, GlobalBytes));
            var map = Encode(global, dataType, [128], [], [128], [1]);
            var shared = Load(map, [0], 0, 128, 144);

            Assert.Equal(
                Convert.ToHexString(Repeat(group + gap, 8)) + Convert.ToHexString(Repeat("AA", 16)),
                Convert.ToHexString(shared));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void U6Align16BStoresTheLowSixBitsOfEachByte()
    {
        var global = AllocateGlobal(0xFF);
        try
        {
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, [128], [], [128], [1]);
            var source = new byte[128];
            for (var i = 0; i < source.Length; i++)
            {
                source[i] = (byte)(0xC0 | (i % 16));
            }

            Store(map, [0], source);

            Assert.Equal(
                Convert.ToHexString(Repeat(U6Group, 8)) + "FFFF",
                Convert.ToHexString(new ReadOnlySpan<byte>(global, 98)));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void CopiesInTheDirectionATypeDoesNotHaveThrow()
    {
        var global = AllocateGlobal(0);
        try
        {
            var loadOnly = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, [128], [], [128], [1]);
            var storeOnly = Encode(
                global,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
                [128],
                [],
                [128],
                [1],
                swizzle: CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B);

            var store = Assert.Throws<ArgumentException>(() => Store(loadOnly, [0], new byte[128]));
            var load = Assert.Throws<ArgumentException>(() => Load(storeOnly, [0], 0, 128, 128));

            Assert.Equal("tensorMap", store.ParamName);
            Assert.Equal("tensorMap", load.ParamName);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    // The Programming Guide's pattern: the map in shared memory gets the rank, which PTX counts from zero.
    [Theory]
    [InlineData(1, new[] { 2, 3, 4, 5 })]
    [InlineData(2, new[] { 102, 103, 104, 105, 202, 203, 204, 205 })]
    public unsafe void ASharedMapWithItsRankReplacedCopies(int rank, int[] expected)
    {
        var global = AllocateGrid();
        try
        {
            var map = rank == 1
                ? Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32, [8], [], [4], [1])
                : Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32, [8, 12], [32], [4, 2], [1, 1]);
            int[] coordinates = rank == 1 ? [2] : [2, 1];
            var mapAddr = (nint)(&map);
            var result = new int[expected.Length];
            var completed = false;
            CudaCalls.launch(1, 1, () =>
            {
                var destination = AlignToPattern(CudaCalls.sharedArray<byte>("smem", SharedBytes));
                ref var shared = ref CudaCalls.shared<CUtensorMap>("map");
                shared = *(CUtensorMap*)mapAddr;
                var sharedMap = (CUtensorMap*)Unsafe.AsPointer(ref shared);
                CudaCalls.tensormap_replace_rank(CudaCalls.space_shared, sharedMap, (uint)(rank - 1));
                ref var bar = ref CudaCalls.shared<ulong>("bar");
                CudaCalls.mbarrier_init(ref bar, 1);
                var bytes = (uint)(result.Length * sizeof(int));
                var token = CudaCalls.mbarrier_arrive_expect_tx(CudaCalls.sem_release, CudaCalls.scope_cta, CudaCalls.space_shared, ref bar, bytes);
                CudaCalls.cp_async_bulk_tensor(CudaCalls.space_shared, CudaCalls.space_global, destination, sharedMap, coordinates, ref bar);
                completed = CudaCalls.mbarrier_try_wait(ref bar, token);
                new ReadOnlySpan<int>(destination, result.Length).CopyTo(result);
            });

            Assert.True(completed);
            Assert.Equal(expected, result);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    // PTX's 8, 9 and 10 are f32.ftz, f64 and bf16.
    [Theory]
    [InlineData(8, 64)]
    [InlineData(9, 128)]
    [InlineData(10, 32)]
    public unsafe void ReplacedElementTypeSetsTheElementSize(uint elemtype, int bytes)
    {
        var global = AllocateGlobal(0);
        try
        {
            for (var i = 0; i < 256; i++)
            {
                global[i] = (byte)i;
            }

            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8, [64], [], [16], [1]);
            CudaCalls.tensormap_replace_elemtype(CudaCalls.space_global, &map, elemtype);
            var shared = Load(map, [0], 0, (uint)bytes, bytes + 16);

            Assert.Equal(new ReadOnlySpan<byte>(global, bytes).ToArray(), shared[..bytes]);
            Assert.All(shared[bytes..], value => Assert.Equal(Untouched, value));
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void ReplacedSwizzleMode4IsThe96BPattern()
    {
        var global = AllocateRamp();
        try
        {
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64, [8, 4], [64], [8, 4], [1, 1]);
            CudaCalls.tensormap_replace_swizzle_mode(CudaCalls.space_global, &map, 4);
            var shared = Load(map, [0, 0], 0, 256, 256);

            ulong[] expected =
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29,
            ];
            Assert.Equal(expected, MemoryMarshal.Cast<byte, ulong>(shared).ToArray());
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void ReplacedSwizzleAtomicityChangesTheSecondLine()
    {
        var global = AllocateRamp();
        try
        {
            var map = Encode(
                global,
                CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64,
                [8, 4],
                [64],
                [8, 4],
                [1, 1],
                swizzle: CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B);
            CudaCalls.tensormap_replace_swizzle_atomicity(CudaCalls.space_global, &map, 3);
            var shared = Load(map, [0, 0], 0, 256, 256);

            ulong[] expected =
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                24, 25, 26, 27, 28, 29, 30, 31, 16, 17, 18, 19, 20, 21, 22, 23,
            ];
            Assert.Equal(expected, MemoryMarshal.Cast<byte, ulong>(shared).ToArray());
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void ReplacedValuesOutsideThePtxTableThrow()
    {
        var map = default(CUtensorMap);
        var mapAddr = (nint)(&map);

        _ = Assert.Throws<ArgumentOutOfRangeException>(() => CudaCalls.tensormap_replace_rank(CudaCalls.space_global, (CUtensorMap*)mapAddr, 5));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => CudaCalls.tensormap_replace_elemtype(CudaCalls.space_global, (CUtensorMap*)mapAddr, 16));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => CudaCalls.tensormap_replace_swizzle_mode(CudaCalls.space_global, (CUtensorMap*)mapAddr, 5));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => CudaCalls.tensormap_replace_swizzle_atomicity(CudaCalls.space_global, (CUtensorMap*)mapAddr, 4));
    }

    [Fact]
    public unsafe void AnAtomicityThatTheSwizzleModeDoesNotHaveThrows()
    {
        var global = AllocateRamp();
        try
        {
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64, [8, 4], [64], [8, 4], [1, 1]);
            CudaCalls.tensormap_replace_swizzle_mode(CudaCalls.space_global, &map, 1);
            CudaCalls.tensormap_replace_swizzle_atomicity(CudaCalls.space_global, &map, 1);

            var changed = map;
            var error = Assert.Throws<ArgumentException>(() => Load(changed, [0, 0], 0, 256, 256));

            Assert.Equal("atomicity", error.ParamName);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    [Fact]
    public unsafe void AStoreWithANegativeSecondCoordinateThrows()
    {
        var global = AllocateGrid();
        try
        {
            var map = Encode(global, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32, [8, 12], [32], [4, 2], [1, 1]);

            var error = Assert.Throws<ArgumentException>(() => Store(map, [0, -1], new byte[32]));

            Assert.Equal("coordinates", error.ParamName);
        }
        finally
        {
            NativeMemory.AlignedFree(global);
        }
    }

    // 32 UINT64 that hold their own index.
    private static unsafe ulong* AllocateRamp()
    {
        var global = (ulong*)AllocateGlobal(0);
        for (var i = 0; i < 32; i++)
        {
            global[i] = (ulong)i;
        }

        return global;
    }

    [Fact]
    public void RankAndAddressLimitsThrow()
    {
        const CUtensorMapDataType Int32 = CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32;
        const CUtensorMapDataType U4 = CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B;

        Refused("tensorRank", Int32, [8, 4, 1, 1, 1, 1], [32, 128, 128, 128, 128], [4, 2, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]);
        Refused("tensorRank", Int32, [8, 4], [32], [4, 2], [1, 1], CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_16B);
        Refused("globalAddress", Int32, [8, 4], [32], [4, 2], [1, 1], misalignment: 8);
        Refused(
            "globalAddress",
            Int32,
            [8, 4, 1],
            [32, 128],
            [8, 2, 1],
            [1, 1, 1],
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B,
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B,
            misalignment: 16);
        Refused("globalAddress", U4, [128], [], [128], [1], misalignment: 16);
    }

    [Fact]
    public void GlobalShapeLimitsThrow()
    {
        const CUtensorMapDataType Int32 = CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32;
        const CUtensorMapDataType U4 = CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B;

        Refused("globalDim", Int32, [8, 0], [32], [4, 2], [1, 1]);
        Refused("globalDim", Int32, [2147483649, 4], [32], [4, 2], [1, 1]);
        Refused("globalDim", U4, [192], [], [128], [1]);
        Refused("globalDim", CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, [33], [], [32], [1]);
        Refused("globalStrides", Int32, [8, 4], [40], [4, 2], [1, 1]);
        Refused("globalStrides", Int32, [8, 4], [1099511627776], [4, 2], [1, 1]);
        Refused(
            "globalStrides",
            Int32,
            [8, 4, 1],
            [48, 192],
            [8, 2, 1],
            [1, 1, 1],
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B,
            CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B);
        Refused("globalStrides", U4, [128, 4], [80], [128, 2], [1, 1]);
    }

    [Fact]
    public void BoxAndElementStrideLimitsThrow()
    {
        const CUtensorMapDataType Int32 = CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32;

        Refused("boxDim", Int32, [8, 4], [32], [4, 257], [1, 1]);
        Refused("boxDim", CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B, [128], [], [64], [1]);
        Refused("boxDim", Int32, [8, 4], [32], [3, 2], [1, 1]);
        Refused("boxDim", Int32, [16, 4], [64], [16, 2], [1, 1], swizzle: CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B);
        Refused("elementStrides", Int32, [8, 4], [32], [4, 2], [1, 9]);
        Refused("elementStrides", Int32, [8, 4], [32], [4, 2], [0, 1]);
    }

    [Fact]
    public void ModeLimitsThrow()
    {
        Refused(
            "swizzle",
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
            [8, 4, 1],
            [32, 128],
            [8, 2, 1],
            [1, 1, 1],
            CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_32B);
        Refused(
            "swizzle",
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
            [8, 4],
            [32],
            [4, 2],
            [1, 1],
            swizzle: CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_96B);
        Refused(
            "swizzle",
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B,
            [128],
            [],
            [128],
            [1],
            swizzle: CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_32B);
        Refused(
            "swizzle",
            CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
            [128],
            [],
            [128],
            [1],
            swizzle: CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B);
    }

    // Encoding reads nothing at the global address, so a made-up one will do.
    private static unsafe void Refused(
        string parameter,
        CUtensorMapDataType dataType,
        ulong[] dims,
        ulong[] strides,
        uint[] box,
        uint[] elementStrides,
        CUtensorMapInterleave interleave = CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapSwizzle swizzle = CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
        int misalignment = 0)
    {
        var address = (nint)0x10000 + misalignment;
        var error = Assert.Throws<ArgumentException>(() =>
        {
            _ = Encode((void*)address, dataType, dims, strides, box, elementStrides, interleave, swizzle);
        });

        Assert.Equal(parameter, error.ParamName);
    }

    private static unsafe CUtensorMap Encode(
        void* global,
        CUtensorMapDataType dataType,
        ulong[] dims,
        ulong[] strides,
        uint[] box,
        uint[] elementStrides,
        CUtensorMapInterleave interleave = CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapSwizzle swizzle = CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE)
    {
        fixed (ulong* gd = dims, gs = strides)
        fixed (uint* bd = box, es = elementStrides)
        {
            _ = CudaCalls.cuTensorMapEncodeTiled(
                out var map,
                dataType,
                (uint)dims.Length,
                global,
                gd,
                gs,
                bd,
                es,
                interleave,
                swizzle,
                CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            return map;
        }
    }

    // Loads a tile to `offset` bytes into a swizzle pattern and returns `length` bytes from there.
    private static unsafe byte[] Load(CUtensorMap map, int[] coordinates, int offset, uint expectedBytes, int length)
    {
        var result = new byte[length];
        var completed = false;
        var mapPtr = &map;
        var mapAddr = (nint)mapPtr;
        CudaCalls.launch(1, 1, () =>
        {
            var area = CudaCalls.sharedArray<byte>("smem", SharedBytes);
            area.Fill(Untouched);
            var destination = AlignToPattern(area) + offset;
            ref var bar = ref CudaCalls.shared<ulong>("bar");
            CudaCalls.mbarrier_init(ref bar, 1);
            var token = CudaCalls.mbarrier_arrive_expect_tx(CudaCalls.sem_release, CudaCalls.scope_cta, CudaCalls.space_shared, ref bar, expectedBytes);
            CudaCalls.cp_async_bulk_tensor(CudaCalls.space_shared, CudaCalls.space_global, destination, (CUtensorMap*)mapAddr, coordinates, ref bar);
            completed = CudaCalls.mbarrier_try_wait(ref bar, token);
            new ReadOnlySpan<byte>(destination, length).CopyTo(result);
        });

        Assert.True(completed);
        return result;
    }

    private static unsafe void Store(CUtensorMap map, int[] coordinates, byte[] source)
    {
        var mapPtr = &map;
        var mapAddr = (nint)mapPtr;
        CudaCalls.launch(1, 1, () =>
        {
            var area = CudaCalls.sharedArray<byte>("smem", SharedBytes);
            var start = AlignToPattern(area);
            source.CopyTo(new Span<byte>(start, source.Length));
            CudaCalls.cp_async_bulk_tensor(CudaCalls.space_global, CudaCalls.space_shared, (CUtensorMap*)mapAddr, coordinates, start);
        });
    }

    private static unsafe byte* AlignToPattern(Span<byte> shared)
    {
        fixed (byte* raw = shared)
        {
            return (byte*)(((nuint)raw + PatternAlignment - 1) & ~(PatternAlignment - 1));
        }
    }

    private static unsafe byte* AllocateGlobal(byte value)
    {
        var global = (byte*)NativeMemory.AlignedAlloc(GlobalBytes, 64);
        new Span<byte>(global, GlobalBytes).Fill(value);
        return global;
    }

    // An 8 by 12 grid of INT32 that holds 100 * y + x.
    private static unsafe int* AllocateGrid()
    {
        var global = (int*)AllocateGlobal(0);
        for (var i = 0; i < 8 * 12; i++)
        {
            global[i] = (100 * (i / 8)) + (i % 8);
        }

        return global;
    }

    private static byte[] Repeat(string hex, int count) =>
        Convert.FromHexString(string.Concat(Enumerable.Repeat(hex, count)));
}
