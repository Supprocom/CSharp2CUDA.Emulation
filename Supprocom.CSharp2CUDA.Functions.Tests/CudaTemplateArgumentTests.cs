using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class CudaTemplateArgumentTests
{
    [Fact]
    public void AttributeTargetsParametersOnly()
    {
        var usage = typeof(CudaTemplateArgumentAttribute).GetCustomAttribute<AttributeUsageAttribute>();

        Assert.NotNull(usage);
        Assert.Equal(AttributeTargets.Parameter, usage.ValidOn);
    }

    [Fact]
    public void ShflSyncSrcLaneIsNotMarkedAsTemplateArgument()
    {
        var methods = typeof(CudaCalls)
            .GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(method => string.Equals(method.Name, nameof(CudaCalls.__shfl_sync), StringComparison.Ordinal))
            .ToArray();

        Assert.NotEmpty(methods);
        Assert.All(methods, method =>
        {
            var srcLane = method.GetParameters().First(parameter => string.Equals(parameter.Name, "srcLane", StringComparison.Ordinal));
            Assert.Null(srcLane.GetCustomAttribute<CudaTemplateArgumentAttribute>());
        });
    }
}
