using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

public sealed class LibraryReferenceTests
{
    [Fact]
    public void LibraryLoadsByName()
    {
        var library = Assembly.Load("Supprocom.CSharp2CUDA.Emulation");

        Assert.Equal("Supprocom.CSharp2CUDA.Emulation", library.GetName().Name);
    }
}
