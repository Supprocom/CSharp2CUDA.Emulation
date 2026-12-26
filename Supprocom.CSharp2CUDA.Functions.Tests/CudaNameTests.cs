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
        "binary_partition=cooperative_groups::binary_partition",
        "coalesced_threads=cooperative_groups::coalesced_threads",
        "conj=cuda::std::conj",
        "cos=cuda::std::cos",
        "cosh=cuda::std::cosh",
        "cuda_std_aligned_alloc=cuda::std::aligned_alloc",
        "cuda_std_calloc=cuda::std::calloc",
        "cuda_std_free=cuda::std::free",
        "cuda_std_malloc=cuda::std::malloc",
        "delete_array=delete[]",
        "exclusive_scan=cooperative_groups::exclusive_scan",
        "exclusive_scan_update=cooperative_groups::exclusive_scan_update",
        "exp=cuda::std::exp",
        "imag=cuda::std::imag",
        "inclusive_scan=cooperative_groups::inclusive_scan",
        "inclusive_scan_update=cooperative_groups::inclusive_scan_update",
        "invoke_one=cooperative_groups::invoke_one",
        "invoke_one_broadcast=cooperative_groups::invoke_one_broadcast",
        "is_layout_compatible=std::is_layout_compatible_v",
        "is_standard_layout=std::is_standard_layout_v",
        "labeled_partition=cooperative_groups::labeled_partition",
        "launch=<<<grid, block, sharedBytes, stream>>>",
        "launch=<<<grid, block, sharedBytes>>>",
        "launch=cudaLaunchAttributeClusterDimension",
        "log10=cuda::std::log10",
        "log=cuda::std::log",
        "memcpy_async=cooperative_groups::memcpy_async",
        "new_array=new",
        "norm=cuda::std::norm",
        "polar=cuda::std::polar",
        "pow=cuda::std::pow",
        "proj=cuda::std::proj",
        "real=cuda::std::real",
        "reduce=cooperative_groups::reduce",
        "reduce_store_async=cooperative_groups::reduce_store_async",
        "reduce_update_async=cooperative_groups::reduce_update_async",
        "shared=__shared__",
        "sharedArray=__shared__",
        "sharedDynamic=extern __shared__",
        "sin=cuda::std::sin",
        "sinh=cuda::std::sinh",
        "sqrt=cuda::std::sqrt",
        "sync=cooperative_groups::sync",
        "tan=cuda::std::tan",
        "tanh=cuda::std::tanh",
        "this_cluster=cooperative_groups::this_cluster",
        "this_grid=cooperative_groups::this_grid",
        "this_thread_block=cooperative_groups::this_thread_block",
        "tiled_partition=cooperative_groups::tiled_partition",
        "volatileLoad=volatile",
        "volatileStore=volatile",
        "wait=cooperative_groups::wait",
        "wait_prior=cooperative_groups::wait_prior",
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
        (type == typeof(aligned_size_t)
            && property.Name is nameof(aligned_size_t.Align) or nameof(aligned_size_t.Size))
        || (type == typeof(ClusterDimsAttribute)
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
        || (type == typeof(cudaGraphConditionalHandle) && string.Equals(property.Name, nameof(cudaGraphConditionalHandle.Value), StringComparison.Ordinal))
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
