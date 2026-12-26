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
        "cuda_std_aligned_alloc=cuda::std::aligned_alloc",
        "cuda_std_calloc=cuda::std::calloc",
        "cuda_std_free=cuda::std::free",
        "cuda_std_malloc=cuda::std::malloc",
        "delete_array=delete[]",
        "launch=<<<grid, block, sharedBytes>>>",
        "new_array=new",
        "shared=__shared__",
        "sharedArray=__shared__",
        "sharedDynamic=extern __shared__",
        "volatileLoad=volatile",
        "volatileStore=volatile",
    ];

    [Fact]
    public void EveryPublicTypeAndMemberForCudaHasAName()
    {
        var unnamed = new List<string>();
        foreach (var type in typeof(CudaCalls).Assembly.GetExportedTypes())
        {
            if (type == typeof(CudaNameAttribute))
            {
                continue;
            }

            if (type != typeof(CudaCalls) && (type.IsClass || (type.IsValueType && !type.IsEnum)) && !HasName(type))
            {
                unnamed.Add(type.ToString());
            }

            var members = type.GetMethods(Declared).Where(StandsForCuda).Cast<MemberInfo>()
                .Concat(type.GetProperties(Declared))
                .Where(member => !(member.DeclaringType == typeof(CudaCalls)
                    && string.Equals(member.Name, nameof(CudaCalls.deviceHeapBytes), StringComparison.Ordinal)));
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
