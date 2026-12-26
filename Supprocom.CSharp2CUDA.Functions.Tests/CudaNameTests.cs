using System.Reflection;
using System.Runtime.CompilerServices;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class CudaNameTests
{
    private const BindingFlags Declared =
        BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

    /// <summary>Methods of the three static classes whose C# name differs from their CUDA spelling, as "C# name=CUDA spelling".</summary>
    private static readonly string[] Renamed =
    [
        "abs=cuda::std::abs",
        "acos=cuda::std::acos",
        "acosh=cuda::std::acosh",
        "arg=cuda::std::arg",
        "asin=cuda::std::asin",
        "asinh=cuda::std::asinh",
        "atan=cuda::std::atan",
        "atanh=cuda::std::atanh",
        "conj=cuda::std::conj",
        "cos=cuda::std::cos",
        "cosh=cuda::std::cosh",
        "cuda_std_aligned_alloc=cuda::std::aligned_alloc",
        "cuda_std_calloc=cuda::std::calloc",
        "cuda_std_free=cuda::std::free",
        "cuda_std_malloc=cuda::std::malloc",
        "delete_array=delete[]",
        "exp=cuda::std::exp",
        "imag=cuda::std::imag",
        "is_layout_compatible=std::is_layout_compatible_v",
        "is_standard_layout=std::is_standard_layout_v",
        "launch=<<<grid, block, sharedBytes>>>",
        "log=cuda::std::log",
        "log10=cuda::std::log10",
        "new_array=new",
        "norm=cuda::std::norm",
        "polar=cuda::std::polar",
        "pow=cuda::std::pow",
        "proj=cuda::std::proj",
        "real=cuda::std::real",
        "shared=__shared__",
        "sharedArray=__shared__",
        "sharedDynamic=extern __shared__",
        "sin=cuda::std::sin",
        "sinh=cuda::std::sinh",
        "sqrt=cuda::std::sqrt",
        "tan=cuda::std::tan",
        "tanh=cuda::std::tanh",
        "volatileLoad=volatile",
        "volatileStore=volatile",
    ];

    [Fact]
    public void EveryPublicTypeAndMemberForCudaHasAName()
    {
        var unnamed = new List<string>();
        foreach (var type in typeof(CudaCalls).Assembly.GetExportedTypes())
        {
            if (type == typeof(CudaNameAttribute)
                || type == typeof(CudaTemplateArgumentAttribute)
                || type == typeof(CudaConstevalAttribute)
                || type == typeof(cudaResourceDescRes)
                || type == typeof(cudaResourceArray)
                || type == typeof(cudaResourceMipmap)
                || type == typeof(cudaResourceLinear)
                || type == typeof(cudaResourcePitch2D)
                || type == typeof(cudaTextureAddressMode3)
                || type == typeof(cudaTextureBorderColor4)
                || type == typeof(cudaArraySparseTileExtent)
                || type == typeof(CUarrayMapInfoResource)
                || type == typeof(CUarrayMapInfoSparseLevel)
                || type == typeof(CUarrayMapInfoMiptail)
                || type == typeof(CUarrayMapInfoSubresource)
                || type == typeof(CUarrayMapInfoMemHandle))
            {
                continue;
            }

            if (type != typeof(CudaCalls) && (type.IsClass || (type.IsValueType && !type.IsEnum)) && !HasName(type))
            {
                unnamed.Add(type.ToString());
            }

            var members = type.GetMethods(Declared).Where(StandsForCuda).Cast<MemberInfo>()
                .Concat(type.GetProperties(Declared).Where(property => !IsHostOnlyProperty(type, property)));
            unnamed.AddRange(members.Where(member => !HasName(member)).Select(member => $"{type}: {member}"));
        }

        Assert.Empty(unnamed);
    }

    [Fact]
    public void EveryMethodNamedOtherThanInCudaIsListed()
    {
        var renamed = new[] { typeof(CudaCalls), typeof(CudaFloat), typeof(CudaFloatFtz) }
            .SelectMany(type => type.GetMethods(Declared))
            .Where(StandsForCuda)
            .Select(method => (method.Name, Spelling: method.GetCustomAttribute<CudaNameAttribute>()?.Name))
            .Where(pair => !string.Equals(pair.Name, pair.Spelling, StringComparison.Ordinal))
            .Select(pair => $"{pair.Name}={pair.Spelling}")
            .Distinct(StringComparer.Ordinal)
            .Order(StringComparer.Ordinal);

        Assert.Equal(Renamed.Order(StringComparer.Ordinal), renamed);
    }

    private static bool IsHostOnlyProperty(Type type, PropertyInfo property) =>
        (type == typeof(ClusterDimsAttribute)
            && property.Name is nameof(ClusterDimsAttribute.X) or nameof(ClusterDimsAttribute.Y) or nameof(ClusterDimsAttribute.Z))
        || (type == typeof(CutileHintAttribute)
            && property.Name is nameof(CutileHintAttribute.Arch)
                or nameof(CutileHintAttribute.NumCtaInCga)
                or nameof(CutileHintAttribute.Occupancy)
                or nameof(CutileHintAttribute.NumWorkerWarpsPerCta)
                or nameof(CutileHintAttribute.Latency)
                or nameof(CutileHintAttribute.AllowTma))
        || (type == typeof(IDim) && string.Equals(property.Name, nameof(IDim.Value), StringComparison.Ordinal))
        || (type == typeof(IShape)
            && property.Name is nameof(IShape.Rank)
                or nameof(IShape.Dim0)
                or nameof(IShape.Dim1)
                or nameof(IShape.Dim2)
                or nameof(IShape.Dim3))
        || (type == typeof(CudaAlignAttribute) && string.Equals(property.Name, nameof(CudaAlignAttribute.Bytes), StringComparison.Ordinal))
        || (type == typeof(CudaWChar) && string.Equals(property.Name, nameof(CudaWChar.Value), StringComparison.Ordinal))
        || (type == typeof(CudaCalls) && string.Equals(property.Name, nameof(CudaCalls.deviceHeapBytes), StringComparison.Ordinal));

    private static bool HasName(MemberInfo member) =>
        !string.IsNullOrWhiteSpace(member.GetCustomAttribute<CudaNameAttribute>(inherit: false)?.Name);

    // Accessors, operators, overrides of object's methods and compiler-made methods aren't CUDA calls.
    private static bool StandsForCuda(MethodInfo method) =>
        !method.IsSpecialName
        && method.GetBaseDefinition().DeclaringType == method.DeclaringType
        && !method.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false)
        && !(method.DeclaringType == typeof(__float128) && method.Name is "FromBits" or "ToBits")
        && !(string.Equals(method.Name, nameof(Equals), StringComparison.Ordinal)
            && method.GetParameters() is [var other]
            && other.ParameterType == method.DeclaringType);
}
