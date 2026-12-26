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
        "binary_partition=cooperative_groups::binary_partition",
        "coalesced_threads=cooperative_groups::coalesced_threads",
        "cuda_std_aligned_alloc=cuda::std::aligned_alloc",
        "cuda_std_calloc=cuda::std::calloc",
        "cuda_std_free=cuda::std::free",
        "cuda_std_malloc=cuda::std::malloc",
        "delete_array=delete[]",
        "exclusive_scan=cooperative_groups::exclusive_scan",
        "exclusive_scan_update=cooperative_groups::exclusive_scan_update",
        "inclusive_scan=cooperative_groups::inclusive_scan",
        "inclusive_scan_update=cooperative_groups::inclusive_scan_update",
        "invoke_one=cooperative_groups::invoke_one",
        "invoke_one_broadcast=cooperative_groups::invoke_one_broadcast",
        "is_layout_compatible=std::is_layout_compatible_v",
        "is_standard_layout=std::is_standard_layout_v",
        "labeled_partition=cooperative_groups::labeled_partition",
        "launch=<<<grid, block, sharedBytes>>>",
        "launch=cudaLaunchAttributeClusterDimension",
        "memcpy_async=cooperative_groups::memcpy_async",
        "new_array=new",
        "reduce=cooperative_groups::reduce",
        "reduce_store_async=cooperative_groups::reduce_store_async",
        "reduce_update_async=cooperative_groups::reduce_update_async",
        "shared=__shared__",
        "sharedArray=__shared__",
        "sharedDynamic=extern __shared__",
        "sync=cooperative_groups::sync",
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
                || type == typeof(CudaConstevalAttribute))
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
        && !(string.Equals(method.Name, nameof(Equals), StringComparison.Ordinal)
            && method.GetParameters() is [var other]
            && other.ParameterType == method.DeclaringType);
}
