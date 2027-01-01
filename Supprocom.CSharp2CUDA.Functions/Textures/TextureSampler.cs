using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Lock-free sampling, coordinate mapping, decoding, cubemap projection, and mipmap blending.</summary>
internal static unsafe class TextureSampler
{
    // UGG override: UGG7001
    // Why: these are the fixed CUDA channel bit widths, cubemap face count, normalized-integer divisors,
    // and 8-bit fixed-point interpolation constants mandated by the texture specification.
    private const int
        Bits8 = 8,
        Bits16 = 16,
        Bits32 = 32,
        CubeFaces = 6,
        FilterShift = 8,
        FilterMask = 255,
        MaxS8 = 127,
        MaxS16 = 32767;

    private const ulong FilterSteps = 256UL;

    // UGG override: UGG7001
    // Why: fixed IEEE 754 binary32 divisors for 8- and 16-bit signed and unsigned normalized integer formats.
    private const float
        MaxU8F = 255.0f,
        MaxS8F = 127.0f,
        MaxU16F = 65535.0f,
        MaxS16F = 32767.0f;

    // UGG override: UGG7001
    // Why: these are the fixed double-precision 8-bit fixed-point quantization factor, half-step offset, and conservative lower clamp bound.
    private const double
        FilterScale = 256.0,
        HalfStep = 0.5,
        ClampLowBound = -1.0 - HalfStep;

    private const int
        FloatExpShift = 23,
        FloatExpMask = 0xFF,
        FloatSubnormalExp = -149,
        FloatNormalBias = 150;

    private const uint
        FloatSignMask = 0x80000000U,
        FloatMantMask = 0x7FFFFFU,
        FloatImplicitBit = 0x800000U;

    // UGG override: UGG7001
    // Why: fixed CUDA texture sentinel, RGB sRGB channel count, and bilinear tap count per axis.
    private const int
        Disabled = 0,
        BorderIndex = -1,
        ScalarComponents = 1,
        PairComponents = 2,
        QuadComponents = 4,
        SrgbComponentCount = 3,
        LinearTapsPerAxis = 2;

    private enum CubeFace
    {
        PositiveX = 0,
        NegativeX = 1,
        PositiveY = 2,
        NegativeY = 3,
        PositiveZ = 4,
        NegativeZ = 5,
    }

    internal enum TexDimension
    {
        Dim1D,
        Dim2D,
        Dim3D,
        Dim1DLayered,
        Dim2DLayered,
        Cubemap,
        CubemapLayered,
    }

    internal enum TexResultKind
    {
        Float,
        SByte,
        Byte,
        Short,
        UShort,
        Int,
        UInt,
    }

    [StructLayout(LayoutKind.Auto)]
    internal readonly struct TexCoords(float x, float y, float z, int layer)
    {
        public readonly float X = x;
        public readonly float Y = y;
        public readonly float Z = z;
        public readonly int Layer = layer;
    }

    private static class ReturnShape<T>
    {
        public static readonly (TexResultKind Kind, int Components) Value = ShapeOf(TextureValidation.ChannelElement<T>.Desc);
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct AxisSample(int index0, int index1, ulong weight0, ulong weight1)
    {
        public readonly int Index0 = index0;
        private readonly int _index1 = index1;
        private readonly ulong _weight0 = weight0;
        private readonly ulong _weight1 = weight1;

        public static AxisSample One(int index) => new(index, index, 1UL, 0UL);

        public int Index(int tap) => tap == 0 ? Index0 : _index1;

        public ulong Weight(int tap) => tap == 0 ? _weight0 : _weight1;
    }

    // The texels that a read takes along each axis. SeamlessFace is set where they may lie beyond the edge of that face.
    [StructLayout(LayoutKind.Auto)]
    private readonly struct Taps(AxisSample x, AxisSample y, AxisSample z, int? seamlessFace = null)
    {
        public readonly AxisSample X = x;
        public readonly AxisSample Y = y;
        public readonly AxisSample Z = z;
        public readonly int? SeamlessFace = seamlessFace;
    }

    /// <summary>Decodes one floating-point component from a resident texel pointer.</summary>
    internal static float DecodeTexel(
        byte* texel,
        cudaChannelFormatDesc desc,
        cudaTextureReadMode readMode,
        bool sRgb,
        int component)
    {
        return desc.f switch
        {
            cudaChannelFormatKind.cudaChannelFormatKindFloat => desc.x == Bits16
                ? (float)BitConverter.UInt16BitsToHalf(ReadU16(texel, component))
                : ReadF32(texel, component),
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X1
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X2
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X4 =>
                DecodeUnsigned8Normalized(texel[component], sRgb && component < SrgbComponentCount),
            cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized8X1
                or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized8X2
                or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized8X4 =>
                DecodeSigned8Normalized(unchecked((sbyte)texel[component])),
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized16X1
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized16X2
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized16X4 =>
                ReadU16(texel, component) / MaxU16F,
            cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized16X1
                or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized16X2
                or cudaChannelFormatKind.cudaChannelFormatKindSignedNormalized16X4 =>
                DecodeSigned16Normalized(ReadS16(texel, component)),
            cudaChannelFormatKind.cudaChannelFormatKindUnsigned when readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat =>
                desc.x == Bits8
                    ? DecodeUnsigned8Normalized(texel[component], sRgb && component < SrgbComponentCount)
                    : ReadU16(texel, component) / MaxU16F,
            cudaChannelFormatKind.cudaChannelFormatKindSigned when readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat =>
                desc.x == Bits8
                    ? DecodeSigned8Normalized(unchecked((sbyte)texel[component]))
                    : DecodeSigned16Normalized(ReadS16(texel, component)),
            _ => throw new InvalidOperationException("Unsupported floating-point texture channel format."),
        };
    }

    internal static uint DecodeRawComponent(byte* texel, cudaChannelFormatDesc desc, int component) =>
        desc.x switch
        {
            Bits8 => texel[component],
            Bits16 => ReadU16(texel, component),
            _ => ReadU32(texel, component),
        };

    private static ushort ReadU16(byte* texel, int component) =>
        BinaryPrimitives.ReadUInt16LittleEndian(new ReadOnlySpan<byte>(texel + (component * sizeof(ushort)), sizeof(ushort)));

    private static short ReadS16(byte* texel, int component) => unchecked((short)ReadU16(texel, component));

    private static uint ReadU32(byte* texel, int component) =>
        BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(texel + (component * sizeof(uint)), sizeof(uint)));

    private static float ReadF32(byte* texel, int component) =>
        BitConverter.UInt32BitsToSingle(ReadU32(texel, component));

    internal static T Fetch1D<T>(cudaTextureObject_t texObj, int x)
        where T : unmanaged
    {
        var entry = TextureRegistry.GetTextureObject(texObj.Handle);
        var kind = ValidateReturnType<T>(entry, entry.ComponentCount, "Generic return type does not match the texture channel format and read mode.", nameof(texObj));
        if (entry.ResourceDesc.resType == cudaResourceType.cudaResourceTypePitch2D)
        {
            throw new ArgumentException("Texture resource does not support tex1Dfetch.", nameof(texObj));
        }

        var plane = entry.Levels[0];
        if (plane.Width == 0 || x < 0 || (ulong)x >= plane.Width)
        {
            // Per CUDA Runtime API 13.5 §6.35 and AMD HIP (ROCm/clr@0ac913e, hip_texture.cpp:189-190, MIT),
            // addressMode is ignored for cudaResourceTypeLinear (out-of-range fetches return zero),
            // whereas 1D array resources honor cudaAddressModeBorder vs clamp.
            if (plane.Width == 0
                || entry.ResourceDesc.resType == cudaResourceType.cudaResourceTypeLinear
                || entry.TextureDesc.addressMode[0] == cudaTextureAddressMode.cudaAddressModeBorder)
            {
                return default;
            }

            x = x < 0 ? 0 : (int)(plane.Width - 1);
        }

        var isResident = true;
        return ReadTexel<T>(entry, plane, x, 0, 0, kind, ref isResident);
    }

    internal static T Sample<T>(
        cudaTextureObject_t texObj,
        TexDimension dim,
        in TexCoords coords,
        bool hasLevel,
        float level,
        out bool isResident)
        where T : unmanaged
    {
        var entry = TextureRegistry.GetTextureObject(texObj.Handle);
        var kind = ValidateReturnType<T>(entry, entry.ComponentCount, "Generic return type does not match the texture channel format and read mode.", nameof(texObj));
        isResident = true;
        return IsMipmapped(entry, nameof(texObj))
            ? SampleMipmapped<T>(entry, dim, in coords, kind, hasLevel ? level : 0.0f, ref isResident)
            : SamplePlane<T>(entry, entry.Levels[0], dim, in coords, kind, ref isResident);
    }

    private static bool IsMipmapped(TextureObjectEntry entry, string paramName) =>
        entry.ResourceDesc.resType switch
        {
            cudaResourceType.cudaResourceTypeMipmappedArray => true,
            cudaResourceType.cudaResourceTypeLinear =>
                throw new ArgumentException("Texture resource is not a CUDA array or pitched 2D buffer.", paramName),
            _ => false,
        };

    internal static T SampleWithGrad<T>(
        cudaTextureObject_t texObj,
        TexDimension dim,
        in TexCoords coords,
        float4 dx,
        float4 dy,
        out bool isResident)
        where T : unmanaged
    {
        var entry = TextureRegistry.GetTextureObject(texObj.Handle);
        var kind = ValidateReturnType<T>(entry, entry.ComponentCount, "Generic return type does not match the texture channel format and read mode.", nameof(texObj));
        isResident = true;
        return IsMipmapped(entry, nameof(texObj))
            ? SampleMipmapped<T>(entry, dim, in coords, kind, ComputeGradLevel(dim, in coords, entry.Levels[0], dx, dy), ref isResident)
            : SamplePlane<T>(entry, entry.Levels[0], dim, in coords, kind, ref isResident);
    }

    internal static T Gather2D<T>(
        cudaTextureObject_t texObj,
        float x,
        float y,
        int comp,
        out bool isResident)
        where T : unmanaged
    {
        var entry = TextureRegistry.GetTextureObject(texObj.Handle);
        var plane = entry.Levels[0];
        if (entry.ResourceDesc.resType != cudaResourceType.cudaResourceTypeArray
            || plane.Array is not { Is1D: false, Is3D: false, IsLayered: false, IsCubemap: false } arr
            || (arr.Flags & CudaCalls.cudaArrayTextureGather) == 0)
        {
            throw new ArgumentException("tex2Dgather requires a 2D CUDA array created with cudaArrayTextureGather.", nameof(texObj));
        }

        var kind = ValidateReturnType<T>(entry, QuadComponents, "Generic return type does not match the texture gather return type.", nameof(texObj));
        if ((uint)comp >= (uint)entry.ComponentCount)
        {
            throw new ArgumentException("Component index is out of range for the texture channel format.", nameof(comp));
        }

        var am0 = entry.TextureDesc.addressMode[0];
        var am1 = entry.TextureDesc.addressMode[1];
        var normalized = entry.TextureDesc.normalizedCoords != Disabled;
        var i = LinearPosition(x, plane.Width, am0, normalized) >> FilterShift;
        var j = LinearPosition(y, plane.Height, am1, normalized) >> FilterShift;
        var i0 = ApplyAddressMode(i, (long)plane.Width, am0);
        var i1 = ApplyAddressMode(i + 1, (long)plane.Width, am0);
        var j0 = ApplyAddressMode(j, (long)plane.Height, am1);
        var j1 = ApplyAddressMode(j + 1, (long)plane.Height, am1);

        isResident = true;
        Span<int> us = [i0, i1, i1, i0];
        Span<int> vs = [j1, j1, j0, j0];
        if (kind == TexResultKind.Float)
        {
            var sRgb = AppliesSrgb(entry);
            Span<float> c = stackalloc float[QuadComponents];
            for (var k = 0; k < c.Length; k++)
            {
                c[k] = ReadSingleFloat(plane, entry.TextureDesc, us[k], vs[k], 0, comp, sRgb, ref isResident);
            }

            return PackFloat<T>(c, QuadComponents);
        }

        Span<uint> raw = stackalloc uint[QuadComponents];
        for (var k = 0; k < raw.Length; k++)
        {
            raw[k] = ReadSingleRaw(plane, entry.TextureDesc, us[k], vs[k], 0, comp, ref isResident);
        }

        return PackInt<T>(kind, raw, QuadComponents);
    }

    private static T SampleMipmapped<T>(
        TextureObjectEntry entry,
        TexDimension dim,
        in TexCoords coords,
        TexResultKind kind,
        double rawLevel,
        ref bool isResident)
        where T : unmanaged
    {
        var lastLevel = entry.Levels.Length - 1;
        var clamped = ClampLod(rawLevel, entry.TextureDesc, lastLevel);
        if (entry.TextureDesc.mipmapFilterMode == cudaTextureFilterMode.cudaFilterModePoint || kind != TexResultKind.Float)
        {
            var chosen = (int)Math.Floor(clamped + HalfStep);
            if (chosen > lastLevel)
            {
                chosen = lastLevel;
            }

            return SamplePlane<T>(entry, entry.Levels[chosen], dim, in coords, kind, ref isResident);
        }

        var q = (long)Math.Floor((clamped * FilterScale) + HalfStep);
        var d = (int)(q >> FilterShift);
        var f = (ulong)(q & FilterMask);
        return Blend<T>(
            entry, entry.Levels[Math.Min(d, lastLevel)], FilterSteps - f, entry.Levels[Math.Min(d + 1, lastLevel)], f, FilterShift, dim, in coords, ref isResident);
    }

    private static T SamplePlane<T>(
        TextureObjectEntry entry,
        TexPlane plane,
        TexDimension dim,
        in TexCoords coords,
        TexResultKind kind,
        ref bool isResident)
        where T : unmanaged
    {
        if (kind == TexResultKind.Float && entry.TextureDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear)
        {
            return Blend<T>(entry, plane, 1UL, plane, 0UL, 0, dim, in coords, ref isResident);
        }

        var point = FindTaps(plane, entry.TextureDesc, dim, in coords, linear: false);
        return ReadTexel<T>(entry, plane, point.X.Index0, point.Y.Index0, point.Z.Index0, kind, ref isResident);
    }

    // The weighted sum of two planes; the weights add up to 2^weightShift, and weight0 isn't zero.
    private static T Blend<T>(
        TextureObjectEntry entry,
        TexPlane plane0,
        ulong weight0,
        TexPlane plane1,
        ulong weight1,
        int weightShift,
        TexDimension dim,
        in TexCoords coords,
        ref bool isResident)
        where T : unmanaged
    {
        var texDesc = entry.TextureDesc;
        var linear = texDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear;
        var taps0 = FindTaps(plane0, texDesc, dim, in coords, linear);
        var taps1 = weight1 == 0 ? taps0 : FindTaps(plane1, texDesc, dim, in coords, linear);
        var sRgb = AppliesSrgb(entry);
        weightShift += GetSpatialWeightShift(dim, linear);
        Span<float> c = stackalloc float[QuadComponents];
        for (var comp = 0; comp < entry.ComponentCount; comp++)
        {
            var acc = TexAccumulator.Create();
            Accumulate(plane0, texDesc, in taps0, comp, sRgb, weight0, ref acc, ref isResident);
            if (weight1 != 0)
            {
                Accumulate(plane1, texDesc, in taps1, comp, sRgb, weight1, ref acc, ref isResident);
            }

            c[comp] = acc.Finish(weightShift);
        }

        return PackFloat<T>(c, entry.ComponentCount);
    }

    private static T ReadTexel<T>(
        TextureObjectEntry entry,
        TexPlane plane,
        int x,
        int y,
        int z,
        TexResultKind kind,
        ref bool isResident)
        where T : unmanaged
    {
        if (kind != TexResultKind.Float)
        {
            Span<uint> raw = stackalloc uint[QuadComponents];
            for (var comp = 0; comp < plane.ComponentCount; comp++)
            {
                raw[comp] = ReadSingleRaw(plane, entry.TextureDesc, x, y, z, comp, ref isResident);
            }

            return PackInt<T>(kind, raw, plane.ComponentCount);
        }

        var sRgb = AppliesSrgb(entry);
        Span<float> c = stackalloc float[QuadComponents];
        for (var comp = 0; comp < plane.ComponentCount; comp++)
        {
            c[comp] = ReadSingleFloat(plane, entry.TextureDesc, x, y, z, comp, sRgb, ref isResident);
        }

        return PackFloat<T>(c, plane.ComponentCount);
    }

    private static Taps FindTaps(TexPlane plane, cudaTextureDesc texDesc, TexDimension dim, in TexCoords coords, bool linear)
    {
        if (dim is TexDimension.Cubemap or TexDimension.CubemapLayered)
        {
            var (face, m, s, t) = SelectCubeFace(coords.X, coords.Y, coords.Z);
            var seamless = texDesc.seamlessCubemap != Disabled;
            var cubeOffset = dim == TexDimension.CubemapLayered ? ClampCubeOffset(coords.Layer, plane.Slices) : 0;
            return new Taps(
                ComputeCubeAxis(s, m, plane.Width, texDesc.addressMode[0], linear, seamless),
                ComputeCubeAxis(t, m, plane.Width, texDesc.addressMode[1], linear, seamless),
                AxisSample.One(cubeOffset + face),
                seamless && linear ? face : null);
        }

        var norm = texDesc.normalizedCoords != Disabled;
        return new Taps(
            ComputeAxis(coords.X, plane.Width, texDesc.addressMode[0], norm, linear),
            dim is TexDimension.Dim1D or TexDimension.Dim1DLayered
                ? AxisSample.One(0)
                : ComputeAxis(coords.Y, plane.Height, texDesc.addressMode[1], norm, linear),
            dim switch
            {
                TexDimension.Dim3D => ComputeAxis(coords.Z, plane.Slices, texDesc.addressMode[2], norm, linear),
                TexDimension.Dim1DLayered or TexDimension.Dim2DLayered => AxisSample.One(ClampLayer(coords.Layer, plane.Slices)),
                _ => AxisSample.One(0),
            });
    }

    private static void Accumulate(
        TexPlane plane,
        cudaTextureDesc texDesc,
        in Taps taps,
        int comp,
        bool sRgb,
        ulong levelWeight,
        ref TexAccumulator acc,
        ref bool isResident)
    {
        for (var kz = 0; kz < LinearTapsPerAxis; kz++)
        {
            var wz = levelWeight * taps.Z.Weight(kz);
            for (var ky = 0; wz != 0 && ky < LinearTapsPerAxis; ky++)
            {
                var wy = wz * taps.Y.Weight(ky);
                for (var kx = 0; wy != 0 && kx < LinearTapsPerAxis; kx++)
                {
                    var weight = wy * taps.X.Weight(kx);
                    if (weight == 0)
                    {
                        continue;
                    }

                    int ix = taps.X.Index(kx), iy = taps.Y.Index(ky), iz = taps.Z.Index(kz);
                    if (taps.SeamlessFace is { } face && (IsOutside(ix, plane) || IsOutside(iy, plane)))
                    {
                        AccumulateAcrossEdge(plane, texDesc, face, iz - face, ix, iy, comp, sRgb, weight, ref acc, ref isResident);
                        continue;
                    }

                    acc.AddTerm(ReadSingleFloat(plane, texDesc, ix, iy, iz, comp, sRgb, ref isResident), weight);
                }
            }
        }
    }

    private static bool IsOutside(int index, TexPlane cubeFace) => (uint)index >= cubeFace.Width;

    // A texel beyond an edge of a face lies on the neighbouring face; one beyond a corner is the mean of the three there.
    private static void AccumulateAcrossEdge(
        TexPlane plane,
        cudaTextureDesc texDesc,
        int face,
        int cubeOffset,
        int iu,
        int iv,
        int comp,
        bool sRgb,
        ulong weight,
        ref TexAccumulator acc,
        ref bool isResident)
    {
        var size = (int)plane.Width;
        if (IsOutside(iu, plane) && IsOutside(iv, plane))
        {
            var cu = iu < 0 ? 0 : size - 1;
            var cv = iv < 0 ? 0 : size - 1;
            acc.AddCornerTerm(ReadSingleFloat(plane, texDesc, cu, cv, cubeOffset + face, comp, sRgb, ref isResident), weight);
            acc.AddCornerTerm(ReadNeighbor(iu, cv, ref isResident), weight);
            acc.AddCornerTerm(ReadNeighbor(cu, iv, ref isResident), weight);
            return;
        }

        acc.AddTerm(ReadNeighbor(iu, iv, ref isResident), weight);

        float ReadNeighbor(int u, int v, ref bool resident)
        {
            MapSeamlessNeighbor(face, u, v, size, out var neighbor, out var nu, out var nv);
            return ReadSingleFloat(plane, texDesc, nu, nv, cubeOffset + neighbor, comp, sRgb, ref resident);
        }
    }

    private static void MapSeamlessNeighbor(int face, int iu, int iv, int size, out int outFace, out int outU, out int outV)
    {
        var sN = (2L * iu) + 1L - size;
        var tN = (2L * iv) + 1L - size;
        var mN = (long)size;
        var (dx, dy, dz) = (CubeFace)face switch
        {
            CubeFace.PositiveX => (mN, -tN, -sN),
            CubeFace.NegativeX => (-mN, -tN, sN),
            CubeFace.PositiveY => (sN, mN, tN),
            CubeFace.NegativeY => (sN, -mN, -tN),
            CubeFace.PositiveZ => (sN, -tN, mN),
            _ => (-sN, -tN, -mN),
        };

        (outFace, var m, var s, var t) = SelectFace(dx, dy, dz);
        outU = (int)Math.Clamp(((s + m) * size) / (2L * m), 0L, size - 1L);
        outV = (int)Math.Clamp(((t + m) * size) / (2L * m), 0L, size - 1L);
    }

    private static double ComputeGradLevel(
        TexDimension dim,
        in TexCoords coords,
        TexPlane baseLevel,
        float4 dx,
        float4 dy)
    {
        if (dim is TexDimension.Cubemap or TexDimension.CubemapLayered)
        {
            return ComputeCubeGradLevel(in coords, baseLevel.Width, dx, dy);
        }

        // The components beyond the texture's dimensions are zero.
        return LevelOfStep(
            Square(dx.x, baseLevel.Width) + Square(dx.y, baseLevel.Height) + Square(dx.z, baseLevel.Slices),
            Square(dy.x, baseLevel.Width) + Square(dy.y, baseLevel.Height) + Square(dy.z, baseLevel.Slices));

        static double Square(float step, nuint size)
        {
            var texels = (double)step * size;
            return texels * texels;
        }
    }

    // log2 of the longer of two steps in texels, from their squares.
    private static double LevelOfStep(double xSquared, double ySquared)
    {
        var maxSq = Math.Max(xSquared, ySquared);
        return maxSq == 0.0 ? double.NegativeInfinity : HalfStep * CudaCalls.log2(maxSq);
    }

    private static double ComputeCubeGradLevel(in TexCoords coords, nuint faceWidth, float4 dx, float4 dy)
    {
        var (face, m, _, _) = SelectCubeFace(coords.X, coords.Y, coords.Z);
        if (m == 0.0 || double.IsInfinity(m))
        {
            return double.NegativeInfinity;
        }

        var (dsx, dtx) = ProjectCubeGradient(face, dx);
        var (dsy, dty) = ProjectCubeGradient(face, dy);
        var denom = 2.0 * m;
        var width = (double)faceWidth;
        var px0 = (dsx * width) / denom;
        var px1 = (dtx * width) / denom;
        var py0 = (dsy * width) / denom;
        var py1 = (dty * width) / denom;
        return LevelOfStep((px0 * px0) + (px1 * px1), (py0 * py0) + (py1 * py1));
    }

    private static (double Ds, double Dt) ProjectCubeGradient(int face, float4 d) =>
        (CubeFace)face switch
        {
            CubeFace.PositiveX => (-(double)d.z, -(double)d.y),
            CubeFace.NegativeX => ((double)d.z, -(double)d.y),
            CubeFace.PositiveY => ((double)d.x, (double)d.z),
            CubeFace.NegativeY => ((double)d.x, -(double)d.z),
            CubeFace.PositiveZ => ((double)d.x, -(double)d.y),
            _ => (-(double)d.x, -(double)d.y),
        };

    private static double ClampLod(double rawLevel, cudaTextureDesc texDesc, int lastLevel)
    {
        var level = double.IsNaN(rawLevel) ? 0.0 : rawLevel;
        level += texDesc.mipmapLevelBias;
        if (double.IsNaN(level))
        {
            level = 0.0;
        }

        if (level < texDesc.minMipmapLevelClamp)
        {
            level = texDesc.minMipmapLevelClamp;
        }

        if (level > texDesc.maxMipmapLevelClamp)
        {
            level = texDesc.maxMipmapLevelClamp;
        }

        if (level < 0.0)
        {
            return 0.0;
        }

        return level > lastLevel ? lastLevel : level;
    }

    // A direction's face with its major axis m and the face's coordinates s and t, each to be divided by m.
    private static (int Face, double M, double S, double T) SelectCubeFace(float fx, float fy, float fz)
    {
        double x = double.IsNaN(fx) ? 0.0 : fx;
        double y = double.IsNaN(fy) ? 0.0 : fy;
        double z = double.IsNaN(fz) ? 0.0 : fz;
        return x == 0.0 && y == 0.0 && z == 0.0 ? (0, 1.0, 0.0, 0.0) : SelectFace(x, y, z);
    }

    private static (int Face, TValue M, TValue S, TValue T) SelectFace<TValue>(TValue x, TValue y, TValue z)
        where TValue : INumber<TValue>
    {
        TValue ax = TValue.Abs(x), ay = TValue.Abs(y), az = TValue.Abs(z);
        if (ax >= ay && ax >= az)
        {
            return x >= TValue.Zero ? (0, x, -z, -y) : (1, -x, z, -y);
        }

        if (ay >= az)
        {
            return y >= TValue.Zero ? (2, y, x, z) : (3, -y, x, -z);
        }

        return z >= TValue.Zero ? (4, z, x, -y) : (5, -z, -x, -y);
    }

    private static AxisSample ComputeCubeAxis(
        double s,
        double m,
        nuint size,
        cudaTextureAddressMode mode,
        bool linear,
        bool seamless)
    {
        if (double.IsInfinity(m))
        {
            (s, m) = (0.0, 1.0); // the middle of the face
        }

        var (sMant, sExp) = SplitFiniteFloat((float)s);
        var (mMant, mExp) = SplitFiniteFloat((float)m);
        var minExp = Math.Min(sExp, mExp);
        var bigS = sMant << (sExp - minExp);
        var bigM = mMant << (mExp - minExp);
        var sum = bigS + bigM;
        var den = bigM << 1;
        if (!seamless && mode == cudaTextureAddressMode.cudaAddressModeWrap && sum == den)
        {
            sum = BigInteger.Zero;
        }

        if (!linear)
        {
            var rawIdx = (long)FloorDiv(sum * (long)size, den);
            var idx = seamless
                ? (int)Math.Clamp(rawIdx, 0L, (long)size - 1L)
                : ApplyAddressMode(rawIdx, (long)size, mode);
            return AxisSample.One(idx);
        }

        var q = (long)FloorDiv((sum * ((long)size * (long)FilterSteps)) - (bigM * FilterMask), den);
        return LinearTaps(q, (long)size, seamless ? null : mode);
    }

    // The two texels around a position in 1/256 texel. Without a mode, a texel may lie beyond the edge.
    private static AxisSample LinearTaps(long position, long size, cudaTextureAddressMode? mode)
    {
        var first = position >> FilterShift;
        var fraction = (ulong)(position & FilterMask);
        return new AxisSample(Resolve(first), Resolve(first + 1L), FilterSteps - fraction, fraction);

        int Resolve(long index) => mode is { } known ? ApplyAddressMode(index, size, known) : (int)index;
    }

    private static AxisSample ComputeAxis(float coord, nuint size, cudaTextureAddressMode mode, bool normalized, bool linear) =>
        linear
            ? LinearTaps(LinearPosition(coord, size, mode, normalized), (long)size, mode)
            : AxisSample.One(ComputePointIndex(MapCoordinate(coord, size, mode, normalized), (long)size, mode));

    // The first of the two texels around a coordinate, in 1/256 texel.
    private static long LinearPosition(float coord, nuint size, cudaTextureAddressMode mode, bool normalized)
    {
        var b = MapCoordinate(coord, size, mode, normalized) - HalfStep;
        if (mode is cudaTextureAddressMode.cudaAddressModeClamp or cudaTextureAddressMode.cudaAddressModeBorder)
        {
            // Both texels lie outside, however far.
            if (b < ClampLowBound)
            {
                return -2L << FilterShift;
            }

            if (b > (double)size + HalfStep)
            {
                return (long)size << FilterShift;
            }
        }

        return (long)Math.Floor((b * FilterScale) + HalfStep);
    }

    // The coordinate in texels; infinite only where the mode clamps it or reads the border.
    private static double MapCoordinate(float coord, nuint size, cudaTextureAddressMode mode, bool normalized)
    {
        double x = coord;
        if (double.IsNaN(x)
            || (double.IsInfinity(x) && mode is cudaTextureAddressMode.cudaAddressModeWrap or cudaTextureAddressMode.cudaAddressModeMirror))
        {
            x = 0.0;
        }

        if (!normalized)
        {
            return x;
        }

        if (mode == cudaTextureAddressMode.cudaAddressModeWrap)
        {
            x -= Math.Floor(x);
        }
        else if (mode == cudaTextureAddressMode.cudaAddressModeMirror)
        {
            var fl = Math.Floor(x);
            var frac = x - fl;
            var isOdd = (fl - (2.0 * Math.Floor(fl * HalfStep))) != 0.0;
            x = isOdd ? 1.0 - frac : frac;
        }

        return x * size;
    }

    private static int ComputePointIndex(double c, long size, cudaTextureAddressMode mode)
    {
        if (mode is cudaTextureAddressMode.cudaAddressModeClamp or cudaTextureAddressMode.cudaAddressModeBorder)
        {
            if (c < 0.0)
            {
                return ApplyAddressMode(-1L, size, mode);
            }

            if (c >= size)
            {
                return ApplyAddressMode(size, size, mode);
            }
        }

        return ApplyAddressMode((long)Math.Floor(c), size, mode);
    }

    private static int ApplyAddressMode(long index, long size, cudaTextureAddressMode mode)
    {
        if ((ulong)index < (ulong)size)
        {
            return (int)index;
        }

        return mode switch
        {
            cudaTextureAddressMode.cudaAddressModeBorder => BorderIndex,
            cudaTextureAddressMode.cudaAddressModeWrap => (int)PositiveMod(index, size),
            cudaTextureAddressMode.cudaAddressModeMirror => MirrorIndex(index, size),
            _ => index < 0 ? 0 : (int)(size - 1L),
        };
    }

    private static long PositiveMod(long value, long modulus)
    {
        var r = value % modulus;
        return r < 0 ? r + modulus : r;
    }

    private static int MirrorIndex(long value, long size)
    {
        var m = PositiveMod(value, size * 2L);
        return m < size ? (int)m : (int)((size * 2L) - 1L - m);
    }

    private static int ClampLayer(int layer, nuint slices) => Math.Clamp(layer, 0, (int)slices - 1);

    private static int ClampCubeOffset(int layer, nuint slices)
    {
        var numCubes = (int)(slices / CubeFaces);
        return Math.Clamp(layer, 0, numCubes - 1) * CubeFaces;
    }

    private static float ReadSingleFloat(
        TexPlane plane,
        cudaTextureDesc texDesc,
        int x,
        int y,
        int z,
        int comp,
        bool sRgb,
        ref bool isResident)
    {
        if (x < 0 || y < 0 || z < 0)
        {
            return texDesc.borderColor[comp];
        }

        if (!plane.IsMapped(x, y, z))
        {
            isResident = false;
            return 0.0f;
        }

        if (TryDecodeExtendedFloat(plane, x, y, z, sRgb, out var extended))
        {
            return MemoryMarshal.CreateReadOnlySpan(ref extended.x, QuadComponents)[comp];
        }

        return DecodeTexel(plane.TexelAddress(x, y, z), plane.ChannelDesc, texDesc.readMode, sRgb, comp);
    }

    private static bool TryDecodeExtendedFloat(
        TexPlane plane,
        int x,
        int y,
        int z,
        bool sRgb,
        out float4 value)
    {
        var kind = plane.ChannelDesc.f;
        if (TextureValidation.IsBlockCompressed(kind))
        {
            value = BlockCompression.DecodeTexel(plane.SliceAddress(z), plane.RowPitchBytes, kind, x, y, sRgb);
            return true;
        }

        if (kind == cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized1010102)
        {
            var texel = plane.TexelAddress(x, y, z);
            value = BlockCompression.DecodePacked1010102(ReadU32(texel, 0));
            return true;
        }

        if (kind == cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed444)
        {
            var texel = plane.TexelAddress(x, y, z);
            var packed = BlockCompression.DecodePacked444(ReadU32(texel, 0));
            value = new float4
            {
                x = DecodeUnsigned8Normalized(packed.x, sRgb),
                y = DecodeUnsigned8Normalized(packed.y, sRgb),
                z = DecodeUnsigned8Normalized(packed.z, sRgb),
                w = DecodeUnsigned8Normalized(packed.w, false),
            };
            return true;
        }

        value = default;
        return false;
    }

    private static uint ReadSingleRaw(
        TexPlane plane,
        cudaTextureDesc texDesc,
        int x,
        int y,
        int z,
        int comp,
        ref bool isResident)
    {
        if (x < 0 || y < 0 || z < 0)
        {
            return BitConverter.SingleToUInt32Bits(texDesc.borderColor[comp]);
        }

        if (!plane.IsMapped(x, y, z))
        {
            isResident = false;
            return 0U;
        }

        return DecodeRawComponent(plane.TexelAddress(x, y, z), plane.ChannelDesc, comp);
    }

    private static TexResultKind ValidateReturnType<T>(TextureObjectEntry entry, int components, string message, string paramName)
        where T : unmanaged
    {
        var kind = GetResultKind(entry.ChannelDesc, entry.TextureDesc.readMode);
        TextureValidation.ThrowIf(ReturnShape<T>.Value != (kind, components), message, paramName);
        return kind;
    }

    // A fetch returns the element type that its own descriptor reads as, except that half isn't a fetch result.
    // Zero components match no texture.
    private static (TexResultKind Kind, int Components) ShapeOf(cudaChannelFormatDesc desc)
    {
        if (desc.x == 0 || (desc.f == cudaChannelFormatKind.cudaChannelFormatKindFloat && desc.x == Bits16))
        {
            return default;
        }

        var components = desc.y == 0 ? ScalarComponents : desc.z == 0 ? PairComponents : QuadComponents;
        return (GetResultKind(desc, cudaTextureReadMode.cudaReadModeElementType), components);
    }

    private static TexResultKind GetResultKind(cudaChannelFormatDesc desc, cudaTextureReadMode readMode) =>
        desc.f switch
        {
            cudaChannelFormatKind.cudaChannelFormatKindSigned => desc.x switch
            {
                Bits32 => TexResultKind.Int,
                Bits16 => readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat ? TexResultKind.Float : TexResultKind.Short,
                _ => readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat ? TexResultKind.Float : TexResultKind.SByte,
            },
            cudaChannelFormatKind.cudaChannelFormatKindUnsigned => desc.x switch
            {
                Bits32 => TexResultKind.UInt,
                Bits16 => readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat ? TexResultKind.Float : TexResultKind.UShort,
                _ => readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat ? TexResultKind.Float : TexResultKind.Byte,
            },
            _ => TexResultKind.Float,
        };

    private static bool AppliesSrgb(TextureObjectEntry entry) =>
        entry.TextureDesc.sRGB != Disabled && IsSrgbEligible(entry.ChannelDesc, entry.TextureDesc.readMode);

    private static bool IsSrgbEligible(cudaChannelFormatDesc desc, cudaTextureReadMode readMode) =>
        desc.f switch
        {
            cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X1
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X2
                or cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized8X4 => true,
            cudaChannelFormatKind.cudaChannelFormatKindUnsigned =>
                desc.x == Bits8 && readMode == cudaTextureReadMode.cudaReadModeNormalizedFloat,
            _ => false,
        };

    // float, floatN and the integer vectors are their components side by side, so T is read straight from them.
    private static T PackFloat<T>(ReadOnlySpan<float> c, int count)
        where T : unmanaged =>
        Pack<T>(MemoryMarshal.AsBytes(c[..PackedCount(count)]));

    private static T PackInt<T>(TexResultKind kind, ReadOnlySpan<uint> c, int count)
        where T : unmanaged
    {
        var length = PackedCount(count);
        Span<uint> narrowed = stackalloc uint[QuadComponents];
        var bytes = MemoryMarshal.AsBytes(narrowed);
        for (var i = 0; i < length; i++)
        {
            switch (kind)
            {
                case TexResultKind.SByte or TexResultKind.Byte:
                    bytes[i] = (byte)c[i];
                    break;
                case TexResultKind.Short or TexResultKind.UShort:
                    MemoryMarshal.Cast<byte, ushort>(bytes)[i] = (ushort)c[i];
                    break;
                default:
                    narrowed[i] = c[i];
                    break;
            }
        }

        var width = kind switch
        {
            TexResultKind.SByte or TexResultKind.Byte => sizeof(byte),
            TexResultKind.Short or TexResultKind.UShort => sizeof(ushort),
            _ => sizeof(uint),
        };
        return Pack<T>(bytes[..(length * width)]);
    }

    private static int PackedCount(int count) => count is ScalarComponents or PairComponents ? count : QuadComponents;

    private static T Pack<T>(ReadOnlySpan<byte> bytes)
        where T : unmanaged =>
        bytes.Length == sizeof(T) ? MemoryMarshal.Read<T>(bytes) : throw new NotSupportedException();

    private static int GetSpatialWeightShift(TexDimension dim, bool linear)
    {
        if (!linear)
        {
            return 0;
        }

        return dim switch
        {
            TexDimension.Dim1D or TexDimension.Dim1DLayered => FilterShift,
            TexDimension.Dim3D => FilterShift * 3,
            _ => FilterShift * 2,
        };
    }

    private static float DecodeUnsigned8Normalized(byte value, bool applySrgb) =>
        applySrgb ? TextureSrgbTable.ToLinear(value) : value / MaxU8F;

    private static float DecodeSigned8Normalized(sbyte value) =>
        value <= -MaxS8 ? -1.0f : value / MaxS8F;

    private static float DecodeSigned16Normalized(short value) =>
        value <= -MaxS16 ? -1.0f : value / MaxS16F;

    private static (BigInteger Mantissa, int Exponent) SplitFiniteFloat(float value)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);
        var negative = (bits & FloatSignMask) != 0;
        var expField = (int)((bits >> FloatExpShift) & FloatExpMask);
        var frac = bits & FloatMantMask;
        var mantissa = expField == 0 ? frac : frac | FloatImplicitBit;
        var exponent = expField == 0 ? FloatSubnormalExp : expField - FloatNormalBias;
        return (new BigInteger(negative ? -(long)mantissa : (long)mantissa), exponent);
    }

    private static BigInteger FloorDiv(BigInteger numerator, BigInteger denominator)
    {
        var q = BigInteger.DivRem(numerator, denominator, out var rem);
        if (rem.Sign < 0)
        {
            q -= BigInteger.One;
        }

        return q;
    }
}
