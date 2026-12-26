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
        "barrier_arrive_tx=cuda::device::barrier_arrive_tx",
        "barrier_expect_tx=cuda::device::barrier_expect_tx",
        "barrier_native_handle=cuda::device::barrier_native_handle",
        "cp_async_bulk=cuda::ptx::cp_async_bulk",
        "cp_async_bulk_commit_group=cuda::ptx::cp_async_bulk_commit_group",
        "cp_async_bulk_tensor=cuda::ptx::cp_async_bulk_tensor",
        "cp_async_bulk_tensor_1d_global_to_shared=cuda::device::experimental::cp_async_bulk_tensor_1d_global_to_shared",
        "cp_async_bulk_tensor_1d_shared_to_global=cuda::device::experimental::cp_async_bulk_tensor_1d_shared_to_global",
        "cp_async_bulk_tensor_2d_global_to_shared=cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared",
        "cp_async_bulk_tensor_2d_shared_to_global=cuda::device::experimental::cp_async_bulk_tensor_2d_shared_to_global",
        "cp_async_bulk_tensor_3d_global_to_shared=cuda::device::experimental::cp_async_bulk_tensor_3d_global_to_shared",
        "cp_async_bulk_tensor_3d_shared_to_global=cuda::device::experimental::cp_async_bulk_tensor_3d_shared_to_global",
        "cp_async_bulk_tensor_4d_global_to_shared=cuda::device::experimental::cp_async_bulk_tensor_4d_global_to_shared",
        "cp_async_bulk_tensor_4d_shared_to_global=cuda::device::experimental::cp_async_bulk_tensor_4d_shared_to_global",
        "cp_async_bulk_tensor_5d_global_to_shared=cuda::device::experimental::cp_async_bulk_tensor_5d_global_to_shared",
        "cp_async_bulk_tensor_5d_shared_to_global=cuda::device::experimental::cp_async_bulk_tensor_5d_shared_to_global",
        "cp_async_bulk_wait_group_read=cuda::ptx::cp_async_bulk_wait_group_read",
        "cuda_std_aligned_alloc=cuda::std::aligned_alloc",
        "cuda_std_calloc=cuda::std::calloc",
        "cuda_std_free=cuda::std::free",
        "cuda_std_malloc=cuda::std::malloc",
        "delete_array=delete[]",
        "fence_mbarrier_init=cuda::ptx::fence_mbarrier_init",
        "fence_proxy_async=cuda::ptx::fence_proxy_async",
        "fence_proxy_async_generic_sync_restrict=cuda::ptx::fence_proxy_async_generic_sync_restrict",
        "fence_proxy_async_shared_cta=cuda::device::experimental::fence_proxy_async_shared_cta",
        "fence_proxy_tensormap_generic=cuda::ptx::fence_proxy_tensormap_generic",
        "is_layout_compatible=std::is_layout_compatible_v",
        "is_standard_layout=std::is_standard_layout_v",
        "launch=<<<grid, block, sharedBytes>>>",
        "make_pipeline=cuda::make_pipeline",
        "mbarrier_arrive=cuda::ptx::mbarrier_arrive",
        "mbarrier_arrive_expect_tx=cuda::ptx::mbarrier_arrive_expect_tx",
        "mbarrier_init=cuda::ptx::mbarrier_init",
        "mbarrier_try_wait=cuda::ptx::mbarrier_try_wait",
        "mbarrier_try_wait_parity=cuda::ptx::mbarrier_try_wait_parity",
        "memcpy_async=cuda::memcpy_async",
        "new_array=new",
        "pipeline_consumer_wait_prior=cuda::pipeline_consumer_wait_prior",
        "shared=__shared__",
        "sharedArray=__shared__",
        "sharedDynamic=extern __shared__",
        "tensormap_copy_fenceproxy=cuda::ptx::tensormap_copy_fenceproxy",
        "tensormap_cp_fenceproxy=cuda::ptx::tensormap_cp_fenceproxy",
        "tensormap_replace_box_dim=cuda::ptx::tensormap_replace_box_dim",
        "tensormap_replace_element_size=cuda::ptx::tensormap_replace_element_size",
        "tensormap_replace_element_stride=cuda::ptx::tensormap_replace_element_stride",
        "tensormap_replace_elemtype=cuda::ptx::tensormap_replace_elemtype",
        "tensormap_replace_fill_mode=cuda::ptx::tensormap_replace_fill_mode",
        "tensormap_replace_global_address=cuda::ptx::tensormap_replace_global_address",
        "tensormap_replace_global_dim=cuda::ptx::tensormap_replace_global_dim",
        "tensormap_replace_global_stride=cuda::ptx::tensormap_replace_global_stride",
        "tensormap_replace_interleave_layout=cuda::ptx::tensormap_replace_interleave_layout",
        "tensormap_replace_rank=cuda::ptx::tensormap_replace_rank",
        "tensormap_replace_swizzle_atomicity=cuda::ptx::tensormap_replace_swizzle_atomicity",
        "tensormap_replace_swizzle_mode=cuda::ptx::tensormap_replace_swizzle_mode",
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
        (type == typeof(ClusterDimsAttribute)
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
