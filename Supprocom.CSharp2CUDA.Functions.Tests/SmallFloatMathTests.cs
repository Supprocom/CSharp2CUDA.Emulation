using System.Buffers.Binary;
using System.Security.Cryptography;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed class SmallFloatMathTests
{
    private const int InputCount = 65536;
    private const ushort HalfCanonicalNan = 0x7E00;
    private const ushort BFloat16CanonicalNan = 0x7FC0;
    private const ushort BFloat16Infinity = 0x7F80;
    private const ushort MagnitudeMask = 0x7FFF;

    [Theory]
    [InlineData("ceil", "906e11b0b437ee2ba3994a652faafbb251a56e823be6049211a02cbb51b723de")]
    [InlineData("floor", "c56721e9d04497e32d2e0228d3669fae9ee19137b8edaa8bf468d175e11869f0")]
    [InlineData("rint", "2649e804de4be8052d36171a3888f283e530a5201b78c86e1a2b4c2c2c2407d0")]
    [InlineData("trunc", "65143b05e04cdc28f56012c5440b1d82a30f81a495c0eca29ce955d5fdc3f888")]
    [InlineData("exp", "608c213c696b69ed1068ffad77c072bb7b6077f54f58ae277d4e54278020f342")]
    [InlineData("exp2", "6c319b8ad56f1601204b80c99bb4d7bba57cc9ea183fedb7a1382099bb2c5acb")]
    [InlineData("exp10", "c08745752eb728e26321fb749b25eff6cbd92521f553fc0621c53e62e3fb6626")]
    [InlineData("log", "322c994520bd9cc2f82db2af6dd2a93063983c1b8f6603b19b207ad75f17f99a")]
    [InlineData("log2", "25c28eb051f4f6fb8f47410c123002e43303cbd6306f24f19c6cf7b6612d3b00")]
    [InlineData("log10", "7403d4624166cc74789c28bc95718a712652bb33a3412fa5e0cb405b6cdd57f2")]
    [InlineData("sqrt", "72fc6043a8d21ea91d728e1627b582f14dcba8d0ffbbe50889e02898d9947836")]
    [InlineData("rsqrt", "87d0a874cbf78a0e82326401468f258c0f7e28d56f2f65182ca1f9a4499187fb")]
    [InlineData("rcp", "5fd7378a5f83896053b9073ac4f22597d153cfc2dc1e0ac03b77b310830b80a1")]
    [InlineData("sin", "64be3022e5c203f44ed9e22270da52971b3022d0efb0f2a86e77a9a90756c2e3")]
    [InlineData("cos", "04631c5d39cd6ac2e07922ac9783f7bb135613652daaddbb9a95c73519e75c1f")]
    [InlineData("tanh", "fe29dbdff0de41fbffd617d5648cdcab89d76b8291b9e2e9ac08a6fc97f0089c")]
    public void HalfFunctionsMatchReferenceSha256OverAllInputs(string name, string expectedHash)
    {
        var function = GetHalfFunction(name);
        var bytes = new byte[InputCount * sizeof(ushort)];
        for (var i = 0; i < InputCount; i++)
        {
            var result = function(BitConverter.UInt16BitsToHalf((ushort)i));
            var bits = Half.IsNaN(result) ? HalfCanonicalNan : BitConverter.HalfToUInt16Bits(result);
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * sizeof(ushort), sizeof(ushort)), bits);
        }

        Assert.Equal(expectedHash, Convert.ToHexStringLower(SHA256.HashData(bytes)));
    }

    [Theory]
    [InlineData("ceil", "c8b3f810c1e37d116eef03cd4984ad1eed6652474d242da45bad0310d5b4f029")]
    [InlineData("floor", "dbf4cf6d55df333a69b405b286656a5c5ee0c1d54001082b18b8100a75eecb24")]
    [InlineData("rint", "f30877895fef61f516ea2a9889db61b6f8f3c5a74410af9fe92bf9f84d44bed6")]
    [InlineData("trunc", "0083c90d872772d40a5696b97883d73c92a6d2fb8b0848451a71ae099710b5ef")]
    [InlineData("exp", "3c4c43fcea32e4bed52a347938952d81fae5472b0496385521199e722c96a360")]
    [InlineData("exp2", "581a0dbd19c1dc9d6e2d72c67c09c6b2850be5efd47fda33b65831fcbfe85f8c")]
    [InlineData("exp10", "49db539bf2d5b26af99b439226af10cfe5b46d9872b2bfb6b23d25ffe524da02")]
    [InlineData("log", "f64b723b63f38ea2e92206a702166b5f7da8dc1b5fe9846af85ae11b0e3daff8")]
    [InlineData("log2", "e736c5e84c7ba3490fb235a9cf66ecb2c89e1ed13e68491e0edee95d5f910e64")]
    [InlineData("log10", "79fdc8d6ce6112a89be0cdae590f2f114409f5eba5040809c9179564ffda3247")]
    [InlineData("sqrt", "45789768387e17b1d63072fd259d740e2b576becbda8688162b0be2483d18337")]
    [InlineData("rsqrt", "5b33d67ca2d5fd385a60584d8740a2bb1e715ea29b8c6af870d788f4ad0e2be0")]
    [InlineData("rcp", "44526930d22be502dfb530eb6cfe2520b6489e6cbf005c1ccb13bd5023e61c30")]
    [InlineData("sin", "134bbae0262fa4323d5739a2bb22f3f33b10be772ea7ff6cb0b74d49eef67b04")]
    [InlineData("cos", "282240e14f9791311017fa9b219a821e4b2f336eba955573991f8fc692e192e3")]
    [InlineData("tanh", "93b86a43386e016707432e45f56fda72e4312b1c5cd68ccbb588ed7c9cacf0c4")]
    public void BFloat16FunctionsMatchReferenceSha256OverAllInputs(string name, string expectedHash)
    {
        var function = GetBFloat16Function(name);
        var bytes = new byte[InputCount * sizeof(ushort)];
        for (var i = 0; i < InputCount; i++)
        {
            var result = function(new BFloat16((ushort)i));
            var bits = (result.Bits & MagnitudeMask) > BFloat16Infinity ? BFloat16CanonicalNan : result.Bits;
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * sizeof(ushort), sizeof(ushort)), bits);
        }

        Assert.Equal(expectedHash, Convert.ToHexStringLower(SHA256.HashData(bytes)));
    }

    [Fact]
    public void TableRowsMatchExpectedBits()
    {
        Assert.Equal((ushort)0x4000, HalfBits(CudaCalls.hrint(HalfFrom(0x4100))));
        Assert.Equal((ushort)0x8000, HalfBits(CudaCalls.hceil(HalfFrom(0xB800))));
        Assert.Equal((ushort)0x3555, HalfBits(CudaCalls.hrcp(HalfFrom(0x4200))));
        Assert.Equal((ushort)0x3DA8, HalfBits(CudaCalls.hsqrt(HalfFrom(0x4000))));
        Assert.Equal((ushort)0x3EAB, CudaCalls.hrcp(new BFloat16(0x4040)).Bits);
        Assert.Equal((ushort)0x3FB5, CudaCalls.hsqrt(new BFloat16(0x4000)).Bits);
        Assert.Equal((ushort)0x8000, HalfBits(CudaCalls.hsqrt(HalfFrom(0x8000))));
        Assert.Equal((ushort)0xFC00, HalfBits(CudaCalls.hlog(HalfFrom(0x0000))));
    }

    [Fact]
    public void HalfTanhApproxAndPairFormsMatchScalarFunctions()
    {
        for (var i = 0; i < InputCount; i++)
        {
            var h = HalfFrom((ushort)i);
            var hOther = HalfFrom((ushort)((i * 257) ^ 0x5A3C));
            AssertHalfEqual(CudaCalls.htanh(h), CudaCalls.htanh_approx(h));
            AssertPairMatch(CudaCalls.h2ceil(new Half2(h, hOther)), CudaCalls.hceil(h), CudaCalls.hceil(hOther));
            AssertPairMatch(CudaCalls.h2cos(new Half2(h, hOther)), CudaCalls.hcos(h), CudaCalls.hcos(hOther));
            AssertPairMatch(CudaCalls.h2exp(new Half2(h, hOther)), CudaCalls.hexp(h), CudaCalls.hexp(hOther));
            AssertPairMatch(CudaCalls.h2exp10(new Half2(h, hOther)), CudaCalls.hexp10(h), CudaCalls.hexp10(hOther));
            AssertPairMatch(CudaCalls.h2exp2(new Half2(h, hOther)), CudaCalls.hexp2(h), CudaCalls.hexp2(hOther));
            AssertPairMatch(CudaCalls.h2floor(new Half2(h, hOther)), CudaCalls.hfloor(h), CudaCalls.hfloor(hOther));
            AssertPairMatch(CudaCalls.h2log(new Half2(h, hOther)), CudaCalls.hlog(h), CudaCalls.hlog(hOther));
            AssertPairMatch(CudaCalls.h2log10(new Half2(h, hOther)), CudaCalls.hlog10(h), CudaCalls.hlog10(hOther));
            AssertPairMatch(CudaCalls.h2log2(new Half2(h, hOther)), CudaCalls.hlog2(h), CudaCalls.hlog2(hOther));
            AssertPairMatch(CudaCalls.h2rcp(new Half2(h, hOther)), CudaCalls.hrcp(h), CudaCalls.hrcp(hOther));
            AssertPairMatch(CudaCalls.h2rint(new Half2(h, hOther)), CudaCalls.hrint(h), CudaCalls.hrint(hOther));
            AssertPairMatch(CudaCalls.h2rsqrt(new Half2(h, hOther)), CudaCalls.hrsqrt(h), CudaCalls.hrsqrt(hOther));
            AssertPairMatch(CudaCalls.h2sin(new Half2(h, hOther)), CudaCalls.hsin(h), CudaCalls.hsin(hOther));
            AssertPairMatch(CudaCalls.h2sqrt(new Half2(h, hOther)), CudaCalls.hsqrt(h), CudaCalls.hsqrt(hOther));
            AssertPairMatch(CudaCalls.h2tanh(new Half2(h, hOther)), CudaCalls.htanh(h), CudaCalls.htanh(hOther));
            AssertPairMatch(CudaCalls.h2tanh_approx(new Half2(h, hOther)), CudaCalls.htanh_approx(h), CudaCalls.htanh_approx(hOther));
            AssertPairMatch(CudaCalls.h2trunc(new Half2(h, hOther)), CudaCalls.htrunc(h), CudaCalls.htrunc(hOther));
        }
    }

    [Fact]
    public void BFloat16TanhApproxAndPairFormsMatchScalarFunctions()
    {
        for (var i = 0; i < InputCount; i++)
        {
            var bf = new BFloat16((ushort)i);
            var bfOther = new BFloat16((ushort)((i * 257) ^ 0x5A3C));
            AssertBFloat16Equal(CudaCalls.htanh(bf), CudaCalls.htanh_approx(bf));
            AssertPairMatch(CudaCalls.h2ceil(new BFloat16x2(bf, bfOther)), CudaCalls.hceil(bf), CudaCalls.hceil(bfOther));
            AssertPairMatch(CudaCalls.h2cos(new BFloat16x2(bf, bfOther)), CudaCalls.hcos(bf), CudaCalls.hcos(bfOther));
            AssertPairMatch(CudaCalls.h2exp(new BFloat16x2(bf, bfOther)), CudaCalls.hexp(bf), CudaCalls.hexp(bfOther));
            AssertPairMatch(CudaCalls.h2exp10(new BFloat16x2(bf, bfOther)), CudaCalls.hexp10(bf), CudaCalls.hexp10(bfOther));
            AssertPairMatch(CudaCalls.h2exp2(new BFloat16x2(bf, bfOther)), CudaCalls.hexp2(bf), CudaCalls.hexp2(bfOther));
            AssertPairMatch(CudaCalls.h2floor(new BFloat16x2(bf, bfOther)), CudaCalls.hfloor(bf), CudaCalls.hfloor(bfOther));
            AssertPairMatch(CudaCalls.h2log(new BFloat16x2(bf, bfOther)), CudaCalls.hlog(bf), CudaCalls.hlog(bfOther));
            AssertPairMatch(CudaCalls.h2log10(new BFloat16x2(bf, bfOther)), CudaCalls.hlog10(bf), CudaCalls.hlog10(bfOther));
            AssertPairMatch(CudaCalls.h2log2(new BFloat16x2(bf, bfOther)), CudaCalls.hlog2(bf), CudaCalls.hlog2(bfOther));
            AssertPairMatch(CudaCalls.h2rcp(new BFloat16x2(bf, bfOther)), CudaCalls.hrcp(bf), CudaCalls.hrcp(bfOther));
            AssertPairMatch(CudaCalls.h2rint(new BFloat16x2(bf, bfOther)), CudaCalls.hrint(bf), CudaCalls.hrint(bfOther));
            AssertPairMatch(CudaCalls.h2rsqrt(new BFloat16x2(bf, bfOther)), CudaCalls.hrsqrt(bf), CudaCalls.hrsqrt(bfOther));
            AssertPairMatch(CudaCalls.h2sin(new BFloat16x2(bf, bfOther)), CudaCalls.hsin(bf), CudaCalls.hsin(bfOther));
            AssertPairMatch(CudaCalls.h2sqrt(new BFloat16x2(bf, bfOther)), CudaCalls.hsqrt(bf), CudaCalls.hsqrt(bfOther));
            AssertPairMatch(CudaCalls.h2tanh(new BFloat16x2(bf, bfOther)), CudaCalls.htanh(bf), CudaCalls.htanh(bfOther));
            AssertPairMatch(CudaCalls.h2tanh_approx(new BFloat16x2(bf, bfOther)), CudaCalls.htanh_approx(bf), CudaCalls.htanh_approx(bfOther));
            AssertPairMatch(CudaCalls.h2trunc(new BFloat16x2(bf, bfOther)), CudaCalls.htrunc(bf), CudaCalls.htrunc(bfOther));
        }
    }

    private static Func<Half, Half> GetHalfFunction(string name) => name switch
    {
        "ceil" => CudaCalls.hceil,
        "floor" => CudaCalls.hfloor,
        "rint" => CudaCalls.hrint,
        "trunc" => CudaCalls.htrunc,
        "exp" => CudaCalls.hexp,
        "exp2" => CudaCalls.hexp2,
        "exp10" => CudaCalls.hexp10,
        "log" => CudaCalls.hlog,
        "log2" => CudaCalls.hlog2,
        "log10" => CudaCalls.hlog10,
        "sqrt" => CudaCalls.hsqrt,
        "rsqrt" => CudaCalls.hrsqrt,
        "rcp" => CudaCalls.hrcp,
        "sin" => CudaCalls.hsin,
        "cos" => CudaCalls.hcos,
        "tanh" => CudaCalls.htanh,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown half math function."),
    };

    private static Func<BFloat16, BFloat16> GetBFloat16Function(string name) => name switch
    {
        "ceil" => CudaCalls.hceil,
        "floor" => CudaCalls.hfloor,
        "rint" => CudaCalls.hrint,
        "trunc" => CudaCalls.htrunc,
        "exp" => CudaCalls.hexp,
        "exp2" => CudaCalls.hexp2,
        "exp10" => CudaCalls.hexp10,
        "log" => CudaCalls.hlog,
        "log2" => CudaCalls.hlog2,
        "log10" => CudaCalls.hlog10,
        "sqrt" => CudaCalls.hsqrt,
        "rsqrt" => CudaCalls.hrsqrt,
        "rcp" => CudaCalls.hrcp,
        "sin" => CudaCalls.hsin,
        "cos" => CudaCalls.hcos,
        "tanh" => CudaCalls.htanh,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown bfloat16 math function."),
    };

    private static Half HalfFrom(ushort bits) => BitConverter.UInt16BitsToHalf(bits);

    private static ushort HalfBits(Half value) => BitConverter.HalfToUInt16Bits(value);

    private static void AssertHalfEqual(Half expected, Half actual)
    {
        var expectedBits = Half.IsNaN(expected) ? HalfCanonicalNan : HalfBits(expected);
        var actualBits = Half.IsNaN(actual) ? HalfCanonicalNan : HalfBits(actual);
        Assert.Equal(expectedBits, actualBits);
    }

    private static void AssertBFloat16Equal(BFloat16 expected, BFloat16 actual)
    {
        var expectedBits = (expected.Bits & MagnitudeMask) > BFloat16Infinity ? BFloat16CanonicalNan : expected.Bits;
        var actualBits = (actual.Bits & MagnitudeMask) > BFloat16Infinity ? BFloat16CanonicalNan : actual.Bits;
        Assert.Equal(expectedBits, actualBits);
    }

    private static void AssertPairMatch(Half2 actual, Half expectedX, Half expectedY)
    {
        AssertHalfEqual(expectedX, actual.x);
        AssertHalfEqual(expectedY, actual.y);
    }

    private static void AssertPairMatch(BFloat16x2 actual, BFloat16 expectedX, BFloat16 expectedY)
    {
        AssertBFloat16Equal(expectedX, actual.x);
        AssertBFloat16Equal(expectedY, actual.y);
    }
}
