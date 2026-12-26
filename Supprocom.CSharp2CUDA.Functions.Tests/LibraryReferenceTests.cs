using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class LibraryReferenceTests
{
    [Fact]
    public void LibraryLoadsByName()
    {
        var library = Assembly.Load("Supprocom.CSharp2CUDA.Functions");

        Assert.Equal("Supprocom.CSharp2CUDA.Functions", library.GetName().Name);
    }
}
