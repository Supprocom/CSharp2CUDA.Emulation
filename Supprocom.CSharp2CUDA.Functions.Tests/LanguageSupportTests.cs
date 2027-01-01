using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class LanguageSupportTests
{
    [Fact]
    public void StaticAssertPassesWhenTrueAndThrowsWhenFalse()
    {
        CudaCalls.static_assert(condition: true, "must pass");
        var error = Assert.Throws<InvalidOperationException>(() => CudaCalls.static_assert(condition: false, "bad layout"));
        Assert.Equal("bad layout", error.Message);
    }

    [Fact]
    public void SizeofMatchesCudaLayoutRules()
    {
        Assert.Equal(24, Unsafe.SizeOf<ByteDoubleByte>());
        Assert.Equal(4, Unsafe.SizeOf<CudaWChar>());
        Assert.Equal(32, Unsafe.SizeOf<double4_32a>());
    }

    [Fact]
    public void FuncReturnsCallerMemberUtf8Bytes()
    {
        var bytes = Run();

        Assert.Equal(3, bytes.Length);
        Assert.Equal((byte)'R', bytes[0]);
        Assert.Equal(3082, bytes.Length * 1000 + bytes[0]);
    }

    [Fact]
    public void LayoutTraitsMatchCppRules()
    {
        Assert.True(CudaCalls.is_standard_layout<int>());
        Assert.True(CudaCalls.is_standard_layout<ByteDoubleByte>());
        Assert.True(CudaCalls.is_standard_layout<int4>());
        Assert.True(CudaCalls.is_standard_layout<long2>());
        Assert.True(CudaCalls.is_standard_layout<CudaWChar>());
        Assert.False(CudaCalls.is_standard_layout<MixedAccess>());

        Assert.True(CudaCalls.is_layout_compatible<int, int>());
        Assert.False(CudaCalls.is_layout_compatible<int, uint>());
        Assert.True(CudaCalls.is_layout_compatible<PairA, PairB>());
        Assert.False(CudaCalls.is_layout_compatible<PairA, PairSwapped>());
        Assert.True(CudaCalls.is_layout_compatible<EnumIntA, EnumIntB>());
        Assert.False(CudaCalls.is_layout_compatible<EnumIntA, EnumByte>());
        Assert.False(CudaCalls.is_layout_compatible<AlignedInt, UnalignedInt>());
        Assert.True(CudaCalls.is_layout_compatible<MixedAccess, MixedAccess>());
        Assert.False(CudaCalls.is_layout_compatible<MixedAccess, MixedAccessOther>());
    }

    [Fact]
    public void LayoutCompatibleComparesAlignmentPackingAndLength()
    {
        // alignas(4) is an int's alignment anyway, and alignas(16) a double2's.
        Assert.True(CudaCalls.is_layout_compatible<AlignedTo4, UnalignedInt>());
        Assert.True(CudaCalls.is_layout_compatible<Aligned<double2>, Plain<double2>>());
        Assert.True(CudaCalls.is_layout_compatible<Aligned<Int128>, Plain<Int128>>());
        Assert.False(CudaCalls.is_layout_compatible<Aligned<long>, Plain<long>>());
        Assert.False(CudaCalls.is_layout_compatible<Aligned<decimal>, Plain<decimal>>());

        Assert.False(CudaCalls.is_layout_compatible<double2, TwoDoubles>());
        Assert.False(CudaCalls.is_layout_compatible<UInt128, TwoLongs>());
        Assert.False(CudaCalls.is_layout_compatible<ThreeInts, FourInts>());
        Assert.True(CudaCalls.is_layout_compatible<ThreeInts, AlsoThreeInts>());
        Assert.False(CudaCalls.is_layout_compatible<PackedByteInt, ByteInt>());
        Assert.False(CudaCalls.is_layout_compatible<PackedInt, UnalignedInt>());
        Assert.False(CudaCalls.is_layout_compatible<FixedThree, FixedFour>());

        // no_unique_address has to be on both or on neither.
        Assert.False(CudaCalls.is_layout_compatible<NoUniqueEmptyThenInt, EmptyThenInt>());
        Assert.True(CudaCalls.is_layout_compatible<NoUniqueEmptyThenInt, AlsoNoUniqueEmptyThenInt>());
    }

    [Fact]
    public void LanguageAttributesCarryExpectedTargetsAndValues()
    {
        var defaultCluster = new ClusterDimsAttribute();
        Assert.Equal((0u, 0u, 0u), (defaultCluster.X, defaultCluster.Y, defaultCluster.Z));

        var cluster1 = new ClusterDimsAttribute(4);
        Assert.Equal((4u, 1u, 1u), (cluster1.X, cluster1.Y, cluster1.Z));

        var cluster2 = new ClusterDimsAttribute(2, 3);
        Assert.Equal((2u, 3u, 1u), (cluster2.X, cluster2.Y, cluster2.Z));

        var cluster3 = new ClusterDimsAttribute(2, 2, 2);
        Assert.Equal((2u, 2u, 2u), (cluster3.X, cluster3.Y, cluster3.Z));

        Assert.Equal("__cluster_dims__", typeof(ClusterDimsAttribute).GetCustomAttribute<CudaNameAttribute>()!.Name);
        Assert.Equal(AttributeTargets.Method, typeof(ClusterDimsAttribute).GetCustomAttribute<AttributeUsageAttribute>()!.ValidOn);

        var align = new CudaAlignAttribute(16);
        Assert.Equal(16, align.Bytes);
        Assert.Equal("__align__", typeof(CudaAlignAttribute).GetCustomAttribute<CudaNameAttribute>()!.Name);
        Assert.Equal(AttributeTargets.Struct, typeof(CudaAlignAttribute).GetCustomAttribute<AttributeUsageAttribute>()!.ValidOn);

        Assert.Equal(
            AttributeTargets.Method | AttributeTargets.Constructor,
            typeof(CudaConstevalAttribute).GetCustomAttribute<AttributeUsageAttribute>()!.ValidOn);

        Assert.Equal("no_unique_address", typeof(CudaNoUniqueAddressAttribute).GetCustomAttribute<CudaNameAttribute>()!.Name);
        Assert.Equal(AttributeTargets.Field, typeof(CudaNoUniqueAddressAttribute).GetCustomAttribute<AttributeUsageAttribute>()!.ValidOn);

        Assert.Equal("wchar_t", typeof(CudaWChar).GetCustomAttribute<CudaNameAttribute>()!.Name);
        Assert.Equal(65, new CudaWChar(65).Value);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Plain<T>
        where T : unmanaged
    {
        public T Value;
    }

    [CudaAlign(16)]
    [StructLayout(LayoutKind.Sequential)]
    private struct Aligned<T>
        where T : unmanaged
    {
        public T Value;
    }

    [CudaAlign(4)]
    [StructLayout(LayoutKind.Sequential)]
    private struct AlignedTo4
    {
        public int X;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TwoDoubles
    {
        public double X;
        public double Y;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TwoLongs
    {
        public ulong Low;
        public ulong High;
    }

    [InlineArray(3)]
    private struct ThreeInts
    {
        private int _first;
    }

    [InlineArray(3)]
    private struct AlsoThreeInts
    {
        private int _first;
    }

    [InlineArray(4)]
    private struct FourInts
    {
        private int _first;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct PackedByteInt
    {
        public byte A;
        public int B;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ByteInt
    {
        public byte A;
        public int B;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct PackedInt
    {
        public int X;
    }

    [StructLayout(LayoutKind.Sequential)]
    private unsafe struct FixedThree
    {
        public fixed int Values[3];
    }

    [StructLayout(LayoutKind.Sequential)]
    private unsafe struct FixedFour
    {
        public fixed int Values[4];
    }

    private struct Empty;

    [StructLayout(LayoutKind.Sequential)]
    private struct NoUniqueEmptyThenInt
    {
        [CudaNoUniqueAddress]
        public Empty E;
        public int X;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AlsoNoUniqueEmptyThenInt
    {
        [CudaNoUniqueAddress]
        public Empty E;
        public int X;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct EmptyThenInt
    {
        public Empty E;
        public int X;
    }

    private static byte[] Run() => CudaCalls.__func__().ToArray();

    private enum EnumIntA
    {
        Zero = 0,
    }

    private enum EnumIntB
    {
        Zero = 0,
    }

    private enum EnumByte : byte
    {
        Zero = 0,
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ByteDoubleByte
    {
        public byte A;
        public double B;
        public byte C;
    }

    [CudaAlign(16)]
    [StructLayout(LayoutKind.Sequential)]
    private struct AlignedInt
    {
        public int X;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct UnalignedInt
    {
        public int X;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PairA
    {
        public int First;
        public float Second;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PairB
    {
        public int Alpha;
        public float Beta;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PairSwapped
    {
        public float First;
        public int Second;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MixedAccess
    {
        private int _secret;
        public int Public;

        public int Secret => _secret;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MixedAccessOther
    {
        private int _secret;
        public int Public;

        public int Secret => _secret;
    }
}
