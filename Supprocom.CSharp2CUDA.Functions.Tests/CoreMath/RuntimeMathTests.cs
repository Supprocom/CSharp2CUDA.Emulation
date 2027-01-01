using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests.CoreMath;

// .NET takes these functions from the C library of the system it runs on, so their last bits differ between systems.
// The library gives the same bits everywhere and therefore calls none of them.
public sealed class RuntimeMathTests
{
    private static readonly HashSet<string> Functions =
    [
        "Exp", "ExpM1", "Exp2", "Exp2M1", "Exp10", "Exp10M1", "Log", "LogP1", "Log2", "Log2P1", "Log10", "Log10P1", "Pow",
        "Cbrt", "Hypot", "RootN", "Sin", "Cos", "Tan", "SinCos", "SinPi", "CosPi", "TanPi", "SinCosPi", "Asin", "Acos", "Atan",
        "Atan2", "AsinPi", "AcosPi", "AtanPi", "Atan2Pi", "Sinh", "Cosh", "Tanh", "Asinh", "Acosh", "Atanh",
    ];

    private static readonly HashSet<string> Types = ["Math", "MathF", "Double", "Single", "Half", "Complex"];

    [Fact]
    public void TheLibraryCallsNoneOfDotNetsTranscendentalFunctions()
    {
        using var file = new PEReader(File.OpenRead(typeof(CudaCalls).Assembly.Location));
        var metadata = file.GetMetadataReader();
        var calls = new List<string>();
        foreach (var handle in metadata.MemberReferences)
        {
            var member = metadata.GetMemberReference(handle);
            var name = metadata.GetString(member.Name);

            // A type specification is a call on a generic type, such as .NET's IExponentialFunctions<T>.
            var type = member.Parent.Kind switch
            {
                HandleKind.TypeReference => metadata.GetString(metadata.GetTypeReference((TypeReferenceHandle)member.Parent).Name),
                HandleKind.TypeSpecification when IsFromAnotherAssembly(metadata, (TypeSpecificationHandle)member.Parent) => "a generic type",
                _ => null,
            };
            if (Functions.Contains(name) && (type == "a generic type" || (type is not null && Types.Contains(type))))
                calls.Add($"{type}.{name}");
        }

        Assert.Empty(calls);
    }

    private static bool IsFromAnotherAssembly(MetadataReader metadata, TypeSpecificationHandle type)
    {
        var signature = metadata.GetBlobReader(metadata.GetTypeSpecification(type).Signature);
        return signature.ReadSignatureTypeCode() == SignatureTypeCode.GenericTypeInstance
            && signature.ReadSignatureTypeCode() == SignatureTypeCode.TypeHandle
            && signature.ReadTypeHandle().Kind == HandleKind.TypeReference;
    }
}
