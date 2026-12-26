using Xunit;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class WarpMatrixFragmentTests
{
    [Fact]
    public void RowsF1ToF3Verify16x16AccumulatorElementPositions()
    {
        var input = Enumerable.Range(0, 256).ToArray();
        var lane1Slot0 = 0;
        var lane31Slot0 = 0;
        var lane0Slot1 = 0;

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, int, wmma.no_layout> acc = default;
            wmma.load_matrix_sync(ref acc, ref input[0], 16, wmma.layout_t.mem_row_major);
            if (threadIdx.x == 1)
            {
                lane1Slot0 = acc.x[0];
            }
            else if (threadIdx.x == 31)
            {
                lane31Slot0 = acc.x[0];
            }
            else if (threadIdx.x == 0)
            {
                lane0Slot1 = acc.x[1];
            }
        });

        Assert.Equal(1, lane1Slot0);
        Assert.Equal(31, lane31Slot0);
        Assert.Equal(32, lane0Slot1);
    }

    [Fact]
    public void RowF4Verifies32x8FloatAccumulatorPosition()
    {
        var input = new float[32 * 8];
        for (var r = 0; r < 32; r++)
        {
            for (var c = 0; c < 8; c++)
            {
                input[(r * 8) + c] = (r * 100) + c;
            }
        }

        var value = 0.0f;
        launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m32n8k16, float, wmma.no_layout> acc = default;
            wmma.load_matrix_sync(ref acc, ref input[0], 8, wmma.layout_t.mem_row_major);
            if (threadIdx.x == 17)
            {
                value = acc.x[7];
            }
        });

        // Row 30, col 1.
        Assert.Equal(3001.0f, value);
    }

    [Fact]
    public void RowF5VerifiesHalf16x16OperandRepeatsElements()
    {
        var input = Enumerable.Range(0, 256).Select(i => (Half)i).ToArray();
        var slot0 = Half.Zero;
        var slot8 = Half.Zero;
        var elements = 0;
        var storage = 0;
        var length = 0;

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.load_matrix_sync(ref a, ref input[0], 16);
            if (threadIdx.x == 0)
            {
                slot0 = a.x[0];
                slot8 = a.x[8];
                elements = wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major>.num_elements;
                storage = wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major>.num_storage_elements;
                length = a.x.Length;
            }
        });

        Assert.Equal(Half.Zero, slot0);
        Assert.Equal(slot0, slot8);
        Assert.Equal(16, elements);
        Assert.Equal(16, storage);
        Assert.Equal(16, length);
    }

    [Fact]
    public void RowF6VerifiesRowMajorLoadToColMajorStoreAndUntouchedGaps()
    {
        var input = new float[16 * 24];
        for (var r = 0; r < 16; r++)
        {
            for (var c = 0; c < 24; c++)
            {
                input[(r * 24) + c] = c < 16 ? (r * 24) + c : -999.0f;
            }
        }

        var outputTight = Enumerable.Repeat(-777.0f, 16 * 16).ToArray();
        var outputStrided = Enumerable.Repeat(-555.0f, 16 * 24).ToArray();

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            wmma.load_matrix_sync(ref acc, ref input[0], 24, wmma.layout_t.mem_row_major);
            wmma.store_matrix_sync(ref outputTight[0], in acc, 16, wmma.layout_t.mem_col_major);
            wmma.store_matrix_sync(ref outputStrided[0], in acc, 24, wmma.layout_t.mem_col_major);
        });

        Assert.Equal(24.0f, outputTight[1]);
        for (var r = 0; r < 16; r++)
        {
            for (var c = 0; c < 16; c++)
            {
                var expected = input[(r * 24) + c];
                Assert.Equal(expected, outputTight[(c * 16) + r]);
                Assert.Equal(expected, outputStrided[(c * 24) + r]);
            }

            for (var gap = 16; gap < 24; gap++)
            {
                Assert.Equal(-555.0f, outputStrided[(r * 24) + gap]);
            }
        }
    }

    [Fact]
    public void RowF7VerifiesFillFragmentAndPerLaneScaling()
    {
        var output = new float[256];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            wmma.fill_fragment(ref acc, 2.5f);
            for (var t = 0; t < acc.x.Length; t++)
            {
                acc.x[t] *= 2.0f;
            }

            wmma.store_matrix_sync(ref output[0], in acc, 16, wmma.layout_t.mem_row_major);
        });

        Assert.All(output, value => Assert.Equal(0x40A00000U, BitConverter.SingleToUInt32Bits(value)));
    }

    [Fact]
    public void RowF8RejectsUnalignedLeadingDimensionsAndInvalidLayout()
    {
        var halfData = new Half[16 * 32];
        var floatData = new float[16 * 32];
        var doubleData = new double[8 * 16];
        var intData = new int[16 * 32];
        var byteData = new byte[16 * 32];
        var uintData = new uint[8 * 16];

        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, Half, wmma.row_major> a = default;
            wmma.load_matrix_sync(ref a, ref halfData[0], 17);
        }));
        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> c = default;
            wmma.load_matrix_sync(ref c, ref floatData[0], 6, wmma.layout_t.mem_row_major);
        }));
        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m8n8k4, double, wmma.no_layout> c = default;
            wmma.load_matrix_sync(ref c, ref doubleData[0], 3, wmma.layout_t.mem_row_major);
        }));
        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, int, wmma.no_layout> c = default;
            wmma.store_matrix_sync(ref intData[0], in c, 5, wmma.layout_t.mem_row_major);
        }));
        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m16n16k16, byte, wmma.row_major> a = default;
            wmma.load_matrix_sync(ref a, ref byteData[0], 17);
        }));
        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major> a = default;
            wmma.load_matrix_sync(ref a, ref uintData[0], 33);
        }));
        Assert.Throws<ArgumentException>("ldm", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_a, wmma.m8n8k128, wmma.precision_b1, wmma.row_major> a = default;
            wmma.load_matrix_sync(ref a, ref uintData[0], 129);
        }));
        Assert.Throws<ArgumentOutOfRangeException>("layout", () => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> c = default;
            wmma.load_matrix_sync(ref c, ref floatData[0], 16, (wmma.layout_t)99);
        }));
    }

    [Fact]
    public void RowF11DeadlocksWhenLane31WaitsInSyncthreads()
    {
        var input = new float[256];
        var error = Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            if (threadIdx.x < 31)
            {
                wmma.load_matrix_sync(ref acc, ref input[0], 16, wmma.layout_t.mem_row_major);
            }

            __syncthreads();
        }));

        Assert.Contains("Deadlock", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void RowF12ThrowsWhenLane31ReturnsEarly()
    {
        var input = new float[256];
        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            if (threadIdx.x == 31)
            {
                return;
            }

            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            wmma.load_matrix_sync(ref acc, ref input[0], 16, wmma.layout_t.mem_row_major);
        }));
    }

    [Fact]
    public void RowF13ThrowsForWarpWithFewerThan32Threads()
    {
        var input = new float[256];
        Assert.Throws<InvalidOperationException>(() => launch(1, 16, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            wmma.load_matrix_sync(ref acc, ref input[0], 16, wmma.layout_t.mem_row_major);
        }));
    }

    [Fact]
    public void RowF14AndAllDocumentedCountsMatchSpecification()
    {
        wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major> u4a = default;
        Assert.Equal(8, wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major>.num_elements);
        Assert.Equal(1, wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major>.num_storage_elements);
        Assert.Equal(1, u4a.x.Length);

        Assert.Equal(8, wmma.fragment<wmma.matrix_b, wmma.m8n8k32, wmma.precision_s4, wmma.col_major>.num_elements);
        Assert.Equal(1, wmma.fragment<wmma.matrix_b, wmma.m8n8k32, wmma.precision_s4, wmma.col_major>.num_storage_elements);
        Assert.Equal(32, wmma.fragment<wmma.matrix_a, wmma.m8n8k128, wmma.precision_b1, wmma.row_major>.num_elements);
        Assert.Equal(1, wmma.fragment<wmma.matrix_a, wmma.m8n8k128, wmma.precision_b1, wmma.row_major>.num_storage_elements);

        Assert.Equal(4, wmma.fragment<wmma.matrix_a, wmma.m16n16k8, wmma.precision_tf32, wmma.row_major>.num_elements);
        Assert.Equal(4, wmma.fragment<wmma.matrix_b, wmma.m16n16k8, wmma.precision_tf32, wmma.col_major>.num_elements);
        Assert.Equal(1, wmma.fragment<wmma.matrix_a, wmma.m8n8k4, double, wmma.row_major>.num_elements);
        Assert.Equal(1, wmma.fragment<wmma.matrix_b, wmma.m8n8k4, double, wmma.col_major>.num_elements);
        Assert.Equal(2, wmma.fragment<wmma.accumulator, wmma.m8n8k4, double, wmma.no_layout>.num_elements);

        Assert.Equal(8, wmma.fragment<wmma.matrix_a, wmma.m16n16k16, BFloat16, wmma.row_major>.num_elements);
        Assert.Equal(4, wmma.fragment<wmma.matrix_a, wmma.m8n32k16, BFloat16, wmma.row_major>.num_elements);
        Assert.Equal(16, wmma.fragment<wmma.matrix_b, wmma.m8n32k16, BFloat16, wmma.col_major>.num_elements);
        Assert.Equal(16, wmma.fragment<wmma.matrix_a, wmma.m32n8k16, byte, wmma.row_major>.num_elements);
        Assert.Equal(4, wmma.fragment<wmma.matrix_b, wmma.m32n8k16, sbyte, wmma.col_major>.num_elements);
    }

    [Fact]
    public void AdditionalPositionsAndPackedStridedLoadsMatchRowsPy()
    {
        var bfInput = Enumerable.Range(0, 16 * 32).Select(i => new BFloat16((ushort)(0x3F80 + i))).ToArray();
        var doubleInput = Enumerable.Range(0, 8 * 8).Select(i => (double)i).ToArray();
        var u4Input = new uint[8 * 8];
        for (var r = 0; r < 8; r++)
        {
            for (var w = 0; w < 4; w++)
            {
                u4Input[(r * 8) + w] = (uint)((r * 16) + w + 1);
            }
        }

        var bfVal = (ushort)0;
        var doubleVal = 0.0;
        var u4Words = new uint[32];

        launch(1, 32, () =>
        {
            wmma.fragment<wmma.matrix_b, wmma.m8n32k16, BFloat16, wmma.row_major> bfB = default;
            wmma.load_matrix_sync(ref bfB, ref bfInput[0], 32);
            if (threadIdx.x == 17)
            {
                bfVal = bfB.x[15].Bits;
            }

            wmma.fragment<wmma.accumulator, wmma.m8n8k4, double, wmma.no_layout> dAcc = default;
            wmma.load_matrix_sync(ref dAcc, ref doubleInput[0], 8, wmma.layout_t.mem_row_major);
            if (threadIdx.x == 17)
            {
                doubleVal = dAcc.x[1];
            }

            wmma.fragment<wmma.matrix_a, wmma.m8n8k32, wmma.precision_u4, wmma.row_major> u4A = default;
            wmma.load_matrix_sync(ref u4A, ref u4Input[0], 64);
            u4Words[threadIdx.x] = u4A.x[0];
        });

        Assert.Equal((ushort)(0x3F80 + (15 * 32) + 17), bfVal);
        Assert.Equal((6 * 8) + 1, doubleVal);
        for (var lane = 0; lane < 32; lane++)
        {
            Assert.Equal((uint)(((lane / 4) * 16) + (lane % 4) + 1), u4Words[lane]);
        }
    }

    [Fact]
    public void DisagreeingLanesOnMptrLdmOrLayoutThrow()
    {
        var inputA = new float[512];
        var inputB = new float[512];

        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            if (threadIdx.x == 0)
            {
                wmma.load_matrix_sync(ref acc, ref inputA[0], 16, wmma.layout_t.mem_row_major);
            }
            else
            {
                wmma.load_matrix_sync(ref acc, ref inputB[0], 16, wmma.layout_t.mem_row_major);
            }
        }));

        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            var ldm = threadIdx.x == 0 ? 16U : 20U;
            wmma.load_matrix_sync(ref acc, ref inputA[0], ldm, wmma.layout_t.mem_row_major);
        }));

        Assert.Throws<InvalidOperationException>(() => launch(1, 32, () =>
        {
            wmma.fragment<wmma.accumulator, wmma.m16n16k16, float, wmma.no_layout> acc = default;
            var layout = threadIdx.x == 0 ? wmma.layout_t.mem_row_major : wmma.layout_t.mem_col_major;
            wmma.load_matrix_sync(ref acc, ref inputA[0], 16, layout);
        }));
    }
}
