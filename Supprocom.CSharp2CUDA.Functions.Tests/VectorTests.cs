using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class VectorTests
{
    /// <summary>
    /// The alignment table of the CUDA Programming Guide (C++ Language Extensions, "Built-in Types"), and dim3,
    /// which is three unsigned values like uint3. long1 to long4 are left out: their size depends on the platform.
    /// </summary>
    private static readonly (Type Type, int Size, int Alignment)[] Table =
    [
        (typeof(char1), 1, 1), (typeof(char2), 2, 2), (typeof(char3), 3, 1), (typeof(char4), 4, 4),
        (typeof(uchar1), 1, 1), (typeof(uchar2), 2, 2), (typeof(uchar3), 3, 1), (typeof(uchar4), 4, 4),
        (typeof(short1), 2, 2), (typeof(short2), 4, 4), (typeof(short3), 6, 2), (typeof(short4), 8, 8),
        (typeof(ushort1), 2, 2), (typeof(ushort2), 4, 4), (typeof(ushort3), 6, 2), (typeof(ushort4), 8, 8),
        (typeof(int1), 4, 4), (typeof(int2), 8, 8), (typeof(int3), 12, 4), (typeof(int4), 16, 16),
        (typeof(uint1), 4, 4), (typeof(uint2), 8, 8), (typeof(uint3), 12, 4), (typeof(uint4), 16, 16),
        (typeof(longlong1), 8, 8), (typeof(longlong2), 16, 16), (typeof(longlong3), 24, 8), (typeof(longlong4), 32, 16),
        (typeof(ulonglong1), 8, 8), (typeof(ulonglong2), 16, 16), (typeof(ulonglong3), 24, 8), (typeof(ulonglong4), 32, 16),
        (typeof(float1), 4, 4), (typeof(float2), 8, 8), (typeof(float3), 12, 4), (typeof(float4), 16, 16),
        (typeof(double1), 8, 8), (typeof(double2), 16, 16), (typeof(double3), 24, 8), (typeof(double4), 32, 16),
        (typeof(dim3), 12, 4),
        (typeof(Half2), 4, 4),
        (typeof(BFloat16x2), 4, 4),
        (typeof(__half_raw), 2, 2),
        (typeof(__half2_raw), 4, 4),
        (typeof(__nv_bfloat16_raw), 2, 2),
        (typeof(__nv_bfloat162_raw), 4, 4),
    ];

    private static readonly Dictionary<Type, string> NonBuiltInCudaNames = new()
    {
        [typeof(Half2)] = "__half2",
        [typeof(BFloat16x2)] = "__nv_bfloat162",
        [typeof(__half_raw)] = "__half_raw",
        [typeof(__half2_raw)] = "__half2_raw",
        [typeof(__nv_bfloat16_raw)] = "__nv_bfloat16_raw",
        [typeof(__nv_bfloat162_raw)] = "__nv_bfloat162_raw",
    };

    public static TheoryData<Type, int, int> Layouts()
    {
        var data = new TheoryData<Type, int, int>();
        foreach (var (type, size, alignment) in Table)
        {
            data.Add(type, size, alignment);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Layouts))]
    public void SizeAndAlignmentAreThoseOfTheGuide(Type type, int size, int alignment)
    {
        var measure = typeof(VectorTests)
            .GetMethod(nameof(Measure), BindingFlags.NonPublic | BindingFlags.Static)!
            .MakeGenericMethod(type);
        var (actualSize, offset, probeSize) = ((int, int, int))measure.Invoke(null, null)!;

        Assert.Equal(size, actualSize);
        Assert.Equal(alignment, offset);
        Assert.Equal((alignment + size + alignment - 1) / alignment * alignment, probeSize);
    }

    [Fact]
    public void EveryPublicStructIsInTheTable()
    {
        var structs = typeof(CudaCalls).Assembly.GetExportedTypes()
            .Where(type => type.IsValueType && !type.IsEnum && type.GetField("x") is not null);

        Assert.Equal(
            Table.Select(row => row.Type.Name).Order(StringComparer.Ordinal),
            structs.Select(type => type.Name).Order(StringComparer.Ordinal));
        Assert.All(
            structs,
            type => Assert.Equal(
                NonBuiltInCudaNames.GetValueOrDefault(type, type.Name),
                type.GetCustomAttribute<CudaNameAttribute>()!.Name));
    }

    [Fact]
    public void Float4AndInt2SitAtCudaOffsetsAfterAnInt()
    {
        var afterInt4 = default(IntThenFloat4);
        var afterInt2 = default(IntThenInt2);

        Assert.Equal(16, Offset(ref afterInt4, ref afterInt4.B));
        Assert.Equal(32, Unsafe.SizeOf<IntThenFloat4>());
        Assert.Equal(8, Offset(ref afterInt2, ref afterInt2.B));
        Assert.Equal(16, Unsafe.SizeOf<IntThenInt2>());
    }

    [Fact]
    public void EveryMakeFunctionSetsTheComponentsInOrder()
    {
        var made = new List<string>();
        foreach (var make in typeof(CudaCalls).GetMethods().Where(m => m.Name.StartsWith("make_", StringComparison.Ordinal)))
        {
            var parameters = make.GetParameters();
            var arguments = parameters
                .Select((p, i) => Convert.ChangeType(i + 1, p.ParameterType, System.Globalization.CultureInfo.InvariantCulture))
                .ToArray();
            var vector = make.Invoke(null, arguments)!;
            var fields = vector.GetType().GetFields();

            Assert.Equal("make_" + vector.GetType().Name, make.Name);
            Assert.Equal(make.Name, make.GetCustomAttribute<CudaNameAttribute>()!.Name);
            Assert.Equal(fields.Select(f => f.Name), parameters.Select(p => p.Name), StringComparer.Ordinal);
            Assert.Equal(arguments, fields.Select(f => f.GetValue(vector)));
            made.Add(vector.GetType().Name);
        }

        Assert.Equal(
            Table
                .Select(row => row.Type)
                .Where(type => !string.Equals(type.Name, "dim3", StringComparison.Ordinal) && !NonBuiltInCudaNames.ContainsKey(type))
                .Select(type => type.Name)
                .Order(StringComparer.Ordinal),
            made.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void EqualityIsThatOfTheComponents()
    {
        // The field that forces the alignment overlaps the components and must not take part.
        Assert.Equal(CudaCalls.make_float2(0.0f, float.NaN), CudaCalls.make_float2(-0.0f, -float.NaN));
        Assert.Equal(
            CudaCalls.make_float2(0.0f, 1.0f).GetHashCode(),
            CudaCalls.make_float2(-0.0f, 1.0f).GetHashCode());
        Assert.True(CudaCalls.make_int4(1, 2, 3, 4) == CudaCalls.make_int4(1, 2, 3, 4));
        Assert.True(CudaCalls.make_int4(1, 2, 3, 4) != CudaCalls.make_int4(1, 2, 3, 5));
        Assert.Equal("float2 { x = 1, y = 2 }", CudaCalls.make_float2(1, 2).ToString());
    }

    [Fact]
    public void Dim3ComponentsThatAreNotGivenAreOne()
    {
        Assert.Equal((1u, 1u, 1u), Parts(new dim3()));
        Assert.Equal((5u, 1u, 1u), Parts(new dim3(5)));
        Assert.Equal((5u, 6u, 1u), Parts(new dim3(5, 6)));
        Assert.Equal((5u, 6u, 7u), Parts(new dim3(5, 6, 7)));
        Assert.Equal((0u, 0u, 0u), Parts(default));
    }

    [Fact]
    public void Dim3ConvertsFromAndToUint3()
    {
        var parts = CudaCalls.make_uint3(2, 3, 4);
        dim3 size = parts;
        uint3 back = size;
        dim3 fromNumber = 9;

        Assert.Equal((2u, 3u, 4u), Parts(size));
        Assert.Equal(parts, back);
        Assert.Equal((2u, 3u, 4u), Parts(new dim3(parts)));
        Assert.Equal((9u, 1u, 1u), Parts(fromNumber));
    }

    private static (uint X, uint Y, uint Z) Parts(dim3 size) => (size.x, size.y, size.z);

    private static int Offset<TOuter, TField>(ref TOuter outer, ref TField field) =>
        (int)Unsafe.ByteOffset(ref Unsafe.As<TOuter, byte>(ref outer), ref Unsafe.As<TField, byte>(ref field));

    private static (int Size, int Offset, int ProbeSize) Measure<T>()
        where T : unmanaged
    {
        var probe = default(AfterByte<T>);
        return (Unsafe.SizeOf<T>(), Offset(ref probe, ref probe.Value), Unsafe.SizeOf<AfterByte<T>>());
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AfterByte<T>
        where T : unmanaged
    {
        public byte First;
        public T Value;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IntThenFloat4
    {
        public int A;
        public float4 B;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IntThenInt2
    {
        public int A;
        public int2 B;
    }
}
