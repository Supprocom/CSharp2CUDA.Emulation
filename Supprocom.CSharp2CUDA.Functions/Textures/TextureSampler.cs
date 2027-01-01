using System.Numerics;
using System.Runtime.CompilerServices;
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
        LinearTapsPerAxis = 2,
        ChannelY = 1,
        ChannelZ = 2;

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

    internal readonly struct TexPlane(
        byte* data,
        TextureArrayEntry? arrayEntry,
        nuint width,
        nuint height,
        nuint slices,
        nuint rowPitchBytes,
        nuint slicePitchBytes,
        nuint elementSize,
        int componentCount,
        cudaChannelFormatDesc channelDesc)
    {
        public readonly byte* Data = data;
        public readonly TextureArrayEntry? ArrayEntry = arrayEntry;
        public readonly nuint Width = width;
        public readonly nuint Height = height;
        public readonly nuint Slices = slices;
        public readonly nuint RowPitchBytes = rowPitchBytes;
        public readonly nuint SlicePitchBytes = slicePitchBytes;
        public readonly nuint ElementSize = elementSize;
        public readonly int ComponentCount = componentCount;
        public readonly cudaChannelFormatDesc ChannelDesc = channelDesc;
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct AxisSample(int index0, int index1, ulong weight0, ulong weight1)
    {
        public readonly int Index0 = index0;
        public readonly int Index1 = index1;
        public readonly ulong Weight0 = weight0;
        public readonly ulong Weight1 = weight1;
    }

    [StructLayout(LayoutKind.Auto)]
    private readonly struct CubeSelection(int face, double m, double s, double t)
    {
        public readonly int Face = face;
        public readonly double M = m;
        public readonly double S = s;
        public readonly double T = t;
    }

    /// <summary>Hook for sparse page residency checks; returns <see langword="true"/> for resident texels.</summary>
    internal static bool TryReadSparseTexel(in TexPlane plane, int x, int y, int z, out byte* texel)
    {
        if (plane.ArrayEntry is { } arrayEntry && !arrayEntry.IsTexelMapped(x, y, z))
        {
            texel = null;
            return false;
        }

        texel = plane.Data
            + ((nuint)z * plane.SlicePitchBytes)
            + ((nuint)y * plane.RowPitchBytes)
            + ((nuint)x * plane.ElementSize);
        return true;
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

    private static ushort ReadU16(byte* texel, int component)
    {
        var p = texel + (component * sizeof(ushort));
        return (ushort)(p[0] | (p[1] << Bits8));
    }

    private static short ReadS16(byte* texel, int component) => unchecked((short)ReadU16(texel, component));

    private static uint ReadU32(byte* texel, int component)
    {
        var p = texel + (component * sizeof(uint));
        return p[0] | ((uint)p[1] << Bits8) | ((uint)p[2] << Bits16) | ((uint)p[3] << (Bits8 * 3));
    }

    private static float ReadF32(byte* texel, int component) =>
        BitConverter.UInt32BitsToSingle(ReadU32(texel, component));

    internal static T Fetch1D<T>(cudaTextureObject_t texObj, int x)
        where T : unmanaged
    {
        var entry = TextureRegistry.GetTextureObject(texObj.Handle);
        var kind = ValidateReturnType<T>(entry, nameof(texObj));
        var plane = GetLinearOrBasePlane(entry, nameof(texObj));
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

        if (!TryReadSparseTexel(in plane, x, 0, 0, out var texel))
        {
            return default;
        }

        if (kind == TexResultKind.Float)
        {
            var sRgb = entry.TextureDesc.sRGB != Disabled && IsSrgbEligible(entry.ChannelDesc, entry.TextureDesc.readMode);
            return ReadAndPackFloat<T>(texel, entry, sRgb);
        }

        return ReadAndPackInt<T>(texel, entry, kind);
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
        var kind = ValidateReturnType<T>(entry, nameof(texObj));
        isResident = true;
        if (entry.MipmappedEntry is { } mip)
        {
            var rawLevel = hasLevel ? level : 0.0f;
            return SampleMipmapped<T>(entry, mip, dim, in coords, kind, rawLevel, ref isResident);
        }

        var plane = GetBasePlane(entry, nameof(texObj));
        return SamplePlane<T>(entry, in plane, dim, in coords, kind, ref isResident);
    }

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
        var kind = ValidateReturnType<T>(entry, nameof(texObj));
        isResident = true;
        if (entry.MipmappedEntry is { } mip)
        {
            var level = ComputeGradLevel(dim, in coords, mip.LevelEntries[0], dx, dy);
            return SampleMipmapped<T>(entry, mip, dim, in coords, kind, level, ref isResident);
        }

        var plane = GetBasePlane(entry, nameof(texObj));
        return SamplePlane<T>(entry, in plane, dim, in coords, kind, ref isResident);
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
        if (entry.ResourceDesc.resType != cudaResourceType.cudaResourceTypeArray
            || entry.ArrayEntry is not { Is1D: false, Is3D: false, IsLayered: false, IsCubemap: false } arr
            || (arr.Flags & CudaCalls.cudaArrayTextureGather) == 0)
        {
            throw new ArgumentException("tex2Dgather requires a 2D CUDA array created with cudaArrayTextureGather.", nameof(texObj));
        }

        var kind = ValidateGatherReturnType<T>(entry, nameof(texObj));
        if ((uint)comp >= (uint)entry.ComponentCount)
        {
            throw new ArgumentException("Component index is out of range for the texture channel format.", nameof(comp));
        }

        var plane = PlaneFromArray(arr);
        var am0 = entry.TextureDesc.addressMode[0];
        var am1 = entry.TextureDesc.addressMode[1];
        var normalized = entry.TextureDesc.normalizedCoords != Disabled;
        var i = ComputeLinearBaseIndex(x, arr.Width, am0, normalized);
        var j = ComputeLinearBaseIndex(y, arr.Height, am1, normalized);
        var i0 = ApplyAddressMode(i, (long)arr.Width, am0);
        var i1 = ApplyAddressMode(i + 1, (long)arr.Width, am0);
        var j0 = ApplyAddressMode(j, (long)arr.Height, am1);
        var j1 = ApplyAddressMode(j + 1, (long)arr.Height, am1);

        isResident = true;
        if (kind == TexResultKind.Float)
        {
            var sRgb = entry.TextureDesc.sRGB != Disabled && IsSrgbEligible(entry.ChannelDesc, entry.TextureDesc.readMode);
            var rx = ReadSingleFloat(in plane, entry.TextureDesc, i0, j1, 0, comp, sRgb, ref isResident);
            var ry = ReadSingleFloat(in plane, entry.TextureDesc, i1, j1, 0, comp, sRgb, ref isResident);
            var rz = ReadSingleFloat(in plane, entry.TextureDesc, i1, j0, 0, comp, sRgb, ref isResident);
            var rw = ReadSingleFloat(in plane, entry.TextureDesc, i0, j0, 0, comp, sRgb, ref isResident);
            var vec = new float4 { x = rx, y = ry, z = rz, w = rw };
            return PackSingle<float4, T>(vec);
        }

        var ix = ReadSingleRaw(in plane, entry.TextureDesc, i0, j1, 0, comp, ref isResident);
        var iy = ReadSingleRaw(in plane, entry.TextureDesc, i1, j1, 0, comp, ref isResident);
        var iz = ReadSingleRaw(in plane, entry.TextureDesc, i1, j0, 0, comp, ref isResident);
        var iw = ReadSingleRaw(in plane, entry.TextureDesc, i0, j0, 0, comp, ref isResident);
        return PackInt<T>(kind, 4, ix, iy, iz, iw);
    }

    private static T SampleMipmapped<T>(
        TextureObjectEntry entry,
        MipmappedArrayEntry mip,
        TexDimension dim,
        in TexCoords coords,
        TexResultKind kind,
        double rawLevel,
        ref bool isResident)
        where T : unmanaged
    {
        var lastLevel = mip.LevelEntries.Length - 1;
        var clamped = ClampLod(rawLevel, entry.TextureDesc, lastLevel);
        if (entry.TextureDesc.mipmapFilterMode == cudaTextureFilterMode.cudaFilterModePoint || kind != TexResultKind.Float)
        {
            var chosen = (int)Math.Floor(clamped + HalfStep);
            if (chosen > lastLevel)
            {
                chosen = lastLevel;
            }

            var plane = PlaneFromArray(mip.LevelEntries[chosen]);
            return SamplePlane<T>(entry, in plane, dim, in coords, kind, ref isResident);
        }

        var q = (long)Math.Floor((clamped * FilterScale) + HalfStep);
        var d = (int)(q >> FilterShift);
        var f = (ulong)(q & FilterMask);
        var d0 = Math.Clamp(d, 0, lastLevel);
        var d1 = Math.Clamp(d + 1, 0, lastLevel);
        var w0 = FilterSteps - f;
        var w1 = f;
        var plane0 = PlaneFromArray(mip.LevelEntries[d0]);
        var plane1 = PlaneFromArray(mip.LevelEntries[d1]);
        var sRgb = entry.TextureDesc.sRGB != Disabled && IsSrgbEligible(entry.ChannelDesc, entry.TextureDesc.readMode);
        var spatialShift = GetSpatialWeightShift(dim, entry.TextureDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear);

        var c0 = 0.0f;
        var c1 = 0.0f;
        var c2 = 0.0f;
        var c3 = 0.0f;
        for (var comp = 0; comp < entry.ComponentCount; comp++)
        {
            var acc = TexAccumulator.Create();
            if (w0 != 0)
            {
                AccumulatePlaneComponent(in plane0, entry.TextureDesc, dim, in coords, comp, sRgb, w0, ref acc, ref isResident);
            }

            if (w1 != 0)
            {
                AccumulatePlaneComponent(in plane1, entry.TextureDesc, dim, in coords, comp, sRgb, w1, ref acc, ref isResident);
            }

            var val = acc.Finish(spatialShift + FilterShift);
            SetFloatComponent(comp, val, ref c0, ref c1, ref c2, ref c3);
        }

        return PackFloat<T>(entry.ComponentCount, c0, c1, c2, c3);
    }

    private static T SamplePlane<T>(
        TextureObjectEntry entry,
        in TexPlane plane,
        TexDimension dim,
        in TexCoords coords,
        TexResultKind kind,
        ref bool isResident)
        where T : unmanaged
    {
        if (kind != TexResultKind.Float)
        {
            return SamplePlaneInt<T>(in plane, entry.TextureDesc, dim, in coords, kind, ref isResident);
        }

        var sRgb = entry.TextureDesc.sRGB != Disabled && IsSrgbEligible(entry.ChannelDesc, entry.TextureDesc.readMode);
        var linear = entry.TextureDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear;
        if (!linear)
        {
            return SamplePlanePointFloat<T>(in plane, entry.TextureDesc, dim, in coords, sRgb, ref isResident);
        }

        var weightShift = GetSpatialWeightShift(dim, linear: true);
        var c0 = 0.0f;
        var c1 = 0.0f;
        var c2 = 0.0f;
        var c3 = 0.0f;
        for (var comp = 0; comp < entry.ComponentCount; comp++)
        {
            var acc = TexAccumulator.Create();
            AccumulatePlaneComponent(in plane, entry.TextureDesc, dim, in coords, comp, sRgb, 1UL, ref acc, ref isResident);
            SetFloatComponent(comp, acc.Finish(weightShift), ref c0, ref c1, ref c2, ref c3);
        }

        return PackFloat<T>(entry.ComponentCount, c0, c1, c2, c3);
    }

    private static T SamplePlanePointFloat<T>(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        TexDimension dim,
        in TexCoords coords,
        bool sRgb,
        ref bool isResident)
        where T : unmanaged
    {
        ResolvePointTexel(in plane, texDesc, dim, in coords, out var ix, out var iy, out var iz);
        var c0 = 0.0f;
        var c1 = 0.0f;
        var c2 = 0.0f;
        var c3 = 0.0f;
        for (var comp = 0; comp < plane.ComponentCount; comp++)
        {
            var val = ReadSingleFloat(in plane, texDesc, ix, iy, iz, comp, sRgb, ref isResident);
            SetFloatComponent(comp, val, ref c0, ref c1, ref c2, ref c3);
        }

        return PackFloat<T>(plane.ComponentCount, c0, c1, c2, c3);
    }

    private static T SamplePlaneInt<T>(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        TexDimension dim,
        in TexCoords coords,
        TexResultKind kind,
        ref bool isResident)
        where T : unmanaged
    {
        ResolvePointTexel(in plane, texDesc, dim, in coords, out var ix, out var iy, out var iz);
        var c0 = 0U;
        var c1 = 0U;
        var c2 = 0U;
        var c3 = 0U;
        for (var comp = 0; comp < plane.ComponentCount; comp++)
        {
            var val = ReadSingleRaw(in plane, texDesc, ix, iy, iz, comp, ref isResident);
            SetRawComponent(comp, val, ref c0, ref c1, ref c2, ref c3);
        }

        return PackInt<T>(kind, plane.ComponentCount, c0, c1, c2, c3);
    }

    private static void ResolvePointTexel(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        TexDimension dim,
        in TexCoords coords,
        out int ix,
        out int iy,
        out int iz)
    {
        var norm = texDesc.normalizedCoords != Disabled;
        if (dim is TexDimension.Cubemap or TexDimension.CubemapLayered)
        {
            var sel = SelectCubeFace(coords.X, coords.Y, coords.Z);
            var seamless = texDesc.seamlessCubemap != Disabled;
            ix = ComputeCubeAxis(sel.S, sel.M, plane.Width, texDesc.addressMode[0], linear: false, seamless).Index0;
            iy = ComputeCubeAxis(sel.T, sel.M, plane.Width, texDesc.addressMode[1], linear: false, seamless).Index0;
            iz = dim == TexDimension.CubemapLayered ? ClampCubeOffset(coords.Layer, plane.Slices) + sel.Face : sel.Face;
            return;
        }

        ix = ComputeAxis(coords.X, plane.Width, texDesc.addressMode[0], norm, linear: false).Index0;
        iy = dim is TexDimension.Dim1D or TexDimension.Dim1DLayered
            ? 0
            : ComputeAxis(coords.Y, plane.Height, texDesc.addressMode[1], norm, linear: false).Index0;
        iz = dim switch
        {
            TexDimension.Dim3D => ComputeAxis(coords.Z, plane.Slices, texDesc.addressMode[2], norm, linear: false).Index0,
            TexDimension.Dim1DLayered or TexDimension.Dim2DLayered => ClampLayer(coords.Layer, plane.Slices),
            _ => 0,
        };
    }

    private static void AccumulatePlaneComponent(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        TexDimension dim,
        in TexCoords coords,
        int comp,
        bool sRgb,
        ulong levelWeight,
        ref TexAccumulator acc,
        ref bool isResident)
    {
        var linear = texDesc.filterMode == cudaTextureFilterMode.cudaFilterModeLinear;
        if (dim is TexDimension.Cubemap or TexDimension.CubemapLayered)
        {
            var cubeOffset = dim == TexDimension.CubemapLayered ? ClampCubeOffset(coords.Layer, plane.Slices) : 0;
            AccumulateCubeComponent(in plane, texDesc, in coords, cubeOffset, comp, sRgb, levelWeight, linear, ref acc, ref isResident);
            return;
        }

        var norm = texDesc.normalizedCoords != Disabled;
        var ax = ComputeAxis(coords.X, plane.Width, texDesc.addressMode[0], norm, linear);
        var ay = dim is TexDimension.Dim1D or TexDimension.Dim1DLayered
            ? new AxisSample(0, 0, 1UL, 0UL)
            : ComputeAxis(coords.Y, plane.Height, texDesc.addressMode[1], norm, linear);
        var az = dim switch
        {
            TexDimension.Dim3D => ComputeAxis(coords.Z, plane.Slices, texDesc.addressMode[2], norm, linear),
            TexDimension.Dim1DLayered or TexDimension.Dim2DLayered => new AxisSample(ClampLayer(coords.Layer, plane.Slices), 0, 1UL, 0UL),
            _ => new AxisSample(0, 0, 1UL, 0UL),
        };
        AccumulateGrid(in plane, texDesc, in ax, in ay, in az, comp, sRgb, levelWeight, ref acc, ref isResident);
    }

    private static void AccumulateGrid(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        in AxisSample ax,
        in AxisSample ay,
        in AxisSample az,
        int comp,
        bool sRgb,
        ulong levelWeight,
        ref TexAccumulator acc,
        ref bool isResident)
    {
        for (var kz = 0; kz < LinearTapsPerAxis; kz++)
        {
            var wz = kz == 0 ? az.Weight0 : az.Weight1;
            if (wz == 0)
            {
                continue;
            }

            var iz = kz == 0 ? az.Index0 : az.Index1;
            var wlz = levelWeight * wz;
            for (var ky = 0; ky < LinearTapsPerAxis; ky++)
            {
                var wy = ky == 0 ? ay.Weight0 : ay.Weight1;
                if (wy == 0)
                {
                    continue;
                }

                var iy = ky == 0 ? ay.Index0 : ay.Index1;
                var wlzy = wlz * wy;
                for (var kx = 0; kx < LinearTapsPerAxis; kx++)
                {
                    var wx = kx == 0 ? ax.Weight0 : ax.Weight1;
                    if (wx == 0)
                    {
                        continue;
                    }

                    var ix = kx == 0 ? ax.Index0 : ax.Index1;
                    var val = ReadSingleFloat(in plane, texDesc, ix, iy, iz, comp, sRgb, ref isResident);
                    acc.AddTerm(val, wlzy * wx);
                }
            }
        }
    }

    private static void AccumulateCubeComponent(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        in TexCoords coords,
        int cubeOffset,
        int comp,
        bool sRgb,
        ulong levelWeight,
        bool linear,
        ref TexAccumulator acc,
        ref bool isResident)
    {
        var sel = SelectCubeFace(coords.X, coords.Y, coords.Z);
        var seamless = texDesc.seamlessCubemap != Disabled;
        var ax = ComputeCubeAxis(sel.S, sel.M, plane.Width, texDesc.addressMode[0], linear, seamless);
        var ay = ComputeCubeAxis(sel.T, sel.M, plane.Width, texDesc.addressMode[1], linear, seamless);
        if (!seamless || !linear)
        {
            var az = new AxisSample(cubeOffset + sel.Face, 0, 1UL, 0UL);
            AccumulateGrid(in plane, texDesc, in ax, in ay, in az, comp, sRgb, levelWeight, ref acc, ref isResident);
            return;
        }

        var size = (int)plane.Width;
        for (var ky = 0; ky < LinearTapsPerAxis; ky++)
        {
            var wy = ky == 0 ? ay.Weight0 : ay.Weight1;
            if (wy == 0)
            {
                continue;
            }

            var iv = ky == 0 ? ay.Index0 : ay.Index1;
            for (var kx = 0; kx < LinearTapsPerAxis; kx++)
            {
                var wx = kx == 0 ? ax.Weight0 : ax.Weight1;
                if (wx == 0)
                {
                    continue;
                }

                var iu = kx == 0 ? ax.Index0 : ax.Index1;
                AccumulateSeamlessCubeTexel(
                    in plane, texDesc, sel.Face, cubeOffset, iu, iv, size, comp, sRgb, levelWeight * wy * wx, ref acc, ref isResident);
            }
        }
    }

    private static void AccumulateSeamlessCubeTexel(
        in TexPlane plane,
        cudaTextureDesc texDesc,
        int face,
        int cubeOffset,
        int iu,
        int iv,
        int size,
        int comp,
        bool sRgb,
        ulong weight,
        ref TexAccumulator acc,
        ref bool isResident)
    {
        var outU = (uint)iu >= (uint)size;
        var outV = (uint)iv >= (uint)size;
        if (!outU && !outV)
        {
            var val = ReadSingleFloat(in plane, texDesc, iu, iv, cubeOffset + face, comp, sRgb, ref isResident);
            acc.AddTerm(val, weight);
            return;
        }

        if (outU && outV)
        {
            var cu = iu < 0 ? 0 : size - 1;
            var cv = iv < 0 ? 0 : size - 1;
            var v0 = ReadSingleFloat(in plane, texDesc, cu, cv, cubeOffset + face, comp, sRgb, ref isResident);
            MapSeamlessNeighbor(face, iu, cv, size, out var f1, out var u1, out var v1Idx);
            var v1 = ReadSingleFloat(in plane, texDesc, u1, v1Idx, cubeOffset + f1, comp, sRgb, ref isResident);
            MapSeamlessNeighbor(face, cu, iv, size, out var f2, out var u2, out var v2Idx);
            var v2 = ReadSingleFloat(in plane, texDesc, u2, v2Idx, cubeOffset + f2, comp, sRgb, ref isResident);
            acc.AddCornerTerm(v0, weight);
            acc.AddCornerTerm(v1, weight);
            acc.AddCornerTerm(v2, weight);
            return;
        }

        MapSeamlessNeighbor(face, iu, iv, size, out var nf, out var nu, out var nv);
        var neighborVal = ReadSingleFloat(in plane, texDesc, nu, nv, cubeOffset + nf, comp, sRgb, ref isResident);
        acc.AddTerm(neighborVal, weight);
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

        var ax = Math.Abs(dx);
        var ay = Math.Abs(dy);
        var az = Math.Abs(dz);
        long m;
        long s;
        long t;
        if (ax >= ay && ax >= az)
        {
            (outFace, m, s, t) = dx >= 0 ? (0, dx, -dz, -dy) : (1, -dx, dz, -dy);
        }
        else if (ay >= az)
        {
            (outFace, m, s, t) = dy >= 0 ? (2, dy, dx, dz) : (3, -dy, dx, -dz);
        }
        else
        {
            (outFace, m, s, t) = dz >= 0 ? (4, dz, dx, -dy) : (5, -dz, -dx, -dy);
        }

        outU = (int)Math.Clamp(((s + m) * size) / (2L * m), 0L, size - 1L);
        outV = (int)Math.Clamp(((t + m) * size) / (2L * m), 0L, size - 1L);
    }

    private static double ComputeGradLevel(
        TexDimension dim,
        in TexCoords coords,
        TextureArrayEntry baseLevel,
        float4 dx,
        float4 dy)
    {
        double pxSq;
        double pySq;
        switch (dim)
        {
            case TexDimension.Dim1D:
            case TexDimension.Dim1DLayered:
                var px1 = (double)dx.x * baseLevel.Width;
                var py1 = (double)dy.x * baseLevel.Width;
                pxSq = px1 * px1;
                pySq = py1 * py1;
                break;
            case TexDimension.Dim2D:
            case TexDimension.Dim2DLayered:
                var px2x = (double)dx.x * baseLevel.Width;
                var px2y = (double)dx.y * baseLevel.Height;
                var py2x = (double)dy.x * baseLevel.Width;
                var py2y = (double)dy.y * baseLevel.Height;
                pxSq = (px2x * px2x) + (px2y * px2y);
                pySq = (py2x * py2x) + (py2y * py2y);
                break;
            case TexDimension.Dim3D:
                var px3x = (double)dx.x * baseLevel.Width;
                var px3y = (double)dx.y * baseLevel.Height;
                var px3z = (double)dx.z * baseLevel.Slices;
                var py3x = (double)dy.x * baseLevel.Width;
                var py3y = (double)dy.y * baseLevel.Height;
                var py3z = (double)dy.z * baseLevel.Slices;
                pxSq = (px3x * px3x) + (px3y * px3y) + (px3z * px3z);
                pySq = (py3x * py3x) + (py3y * py3y) + (py3z * py3z);
                break;
            default:
                return ComputeCubeGradLevel(in coords, baseLevel.Width, dx, dy);
        }

        var maxSq = Math.Max(pxSq, pySq);
        return maxSq == 0.0 ? double.NegativeInfinity : HalfStep * CudaCalls.log2(maxSq);
    }

    private static double ComputeCubeGradLevel(in TexCoords coords, nuint faceWidth, float4 dx, float4 dy)
    {
        var sel = SelectCubeFace(coords.X, coords.Y, coords.Z);
        if (sel.M == 0.0 || double.IsInfinity(sel.M))
        {
            return double.NegativeInfinity;
        }

        var (dsx, dtx) = ProjectCubeGradient(sel.Face, dx);
        var (dsy, dty) = ProjectCubeGradient(sel.Face, dy);
        var denom = 2.0 * sel.M;
        var width = (double)faceWidth;
        var px0 = (dsx * width) / denom;
        var px1 = (dtx * width) / denom;
        var py0 = (dsy * width) / denom;
        var py1 = (dty * width) / denom;
        var maxSq = Math.Max((px0 * px0) + (px1 * px1), (py0 * py0) + (py1 * py1));
        return maxSq == 0.0 ? double.NegativeInfinity : HalfStep * CudaCalls.log2(maxSq);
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

    private static CubeSelection SelectCubeFace(float fx, float fy, float fz)
    {
        double x = double.IsNaN(fx) ? 0.0 : fx;
        double y = double.IsNaN(fy) ? 0.0 : fy;
        double z = double.IsNaN(fz) ? 0.0 : fz;
        var ax = Math.Abs(x);
        var ay = Math.Abs(y);
        var az = Math.Abs(z);
        if (ax == 0.0 && ay == 0.0 && az == 0.0)
        {
            return new CubeSelection(0, 1.0, 0.0, 0.0);
        }

        if (ax >= ay && ax >= az)
        {
            return x >= 0.0
                ? new CubeSelection(0, x, -z, -y)
                : new CubeSelection(1, -x, z, -y);
        }

        if (ay >= az)
        {
            return y >= 0.0
                ? new CubeSelection(2, y, x, z)
                : new CubeSelection(3, -y, x, -z);
        }

        return z >= 0.0
            ? new CubeSelection(4, z, x, -y)
            : new CubeSelection(5, -z, -x, -y);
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
            var u = double.IsInfinity(s) ? HalfStep : ((s / m) + 1.0) * HalfStep;
            var fallback = (float)u;
            return seamless
                ? ComputeSeamlessAxisFromCoord(u * size, (long)size, linear)
                : ComputeAxis(fallback, size, mode, normalized: true, linear);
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
            return new AxisSample(idx, idx, 1UL, 0UL);
        }

        var q = (long)FloorDiv((sum * ((long)size * (long)FilterSteps)) - (bigM * FilterMask), den);
        var i0 = q >> FilterShift;
        var frac = (ulong)(q & FilterMask);
        if (seamless)
        {
            return new AxisSample((int)i0, (int)(i0 + 1L), FilterSteps - frac, frac);
        }

        var r0 = ApplyAddressMode(i0, (long)size, mode);
        var r1 = ApplyAddressMode(i0 + 1L, (long)size, mode);
        return new AxisSample(r0, r1, FilterSteps - frac, frac);
    }

    private static AxisSample ComputeSeamlessAxisFromCoord(double c, long size, bool linear)
    {
        if (!linear)
        {
            var idx = (int)Math.Clamp((long)Math.Floor(c), 0L, size - 1L);
            return new AxisSample(idx, idx, 1UL, 0UL);
        }

        var q = (long)Math.Floor(((c - HalfStep) * FilterScale) + HalfStep);
        var i0 = q >> FilterShift;
        var frac = (ulong)(q & FilterMask);
        return new AxisSample((int)i0, (int)(i0 + 1L), FilterSteps - frac, frac);
    }

    private static AxisSample ComputeAxis(
        float coord,
        nuint size,
        cudaTextureAddressMode mode,
        bool normalized,
        bool linear)
    {
        var c = MapCoordinate(coord, size, mode, normalized, out var isExtreme, out var extremeIndex);
        if (isExtreme)
        {
            var resolved = ApplyAddressMode(extremeIndex, (long)size, mode);
            return new AxisSample(resolved, resolved, linear ? FilterSteps : 1UL, 0UL);
        }

        if (!linear)
        {
            var idx = ComputePointIndex(c, (long)size, mode);
            return new AxisSample(idx, idx, 1UL, 0UL);
        }

        var b = c - HalfStep;
        if (mode is cudaTextureAddressMode.cudaAddressModeClamp or cudaTextureAddressMode.cudaAddressModeBorder)
        {
            if (b < ClampLowBound)
            {
                var edge = ApplyAddressMode(-1L, (long)size, mode);
                return new AxisSample(edge, edge, FilterSteps, 0UL);
            }

            if (b > (double)size + HalfStep)
            {
                var edge = ApplyAddressMode((long)size, (long)size, mode);
                return new AxisSample(edge, edge, FilterSteps, 0UL);
            }
        }

        var q = (long)Math.Floor((b * FilterScale) + HalfStep);
        var i0 = q >> FilterShift;
        var frac = (ulong)(q & FilterMask);
        var r0 = ApplyAddressMode(i0, (long)size, mode);
        var r1 = ApplyAddressMode(i0 + 1L, (long)size, mode);
        return new AxisSample(r0, r1, FilterSteps - frac, frac);
    }

    private static long ComputeLinearBaseIndex(float coord, nuint size, cudaTextureAddressMode mode, bool normalized)
    {
        var c = MapCoordinate(coord, size, mode, normalized, out var isExtreme, out var extremeIndex);
        if (isExtreme)
        {
            return extremeIndex < 0 ? -2L : (long)size;
        }

        var b = c - HalfStep;
        if (mode is cudaTextureAddressMode.cudaAddressModeClamp or cudaTextureAddressMode.cudaAddressModeBorder)
        {
            if (b < ClampLowBound)
            {
                return -2L;
            }

            if (b > (double)size + HalfStep)
            {
                return (long)size;
            }
        }

        return (long)Math.Floor((b * FilterScale) + HalfStep) >> FilterShift;
    }

    private static double MapCoordinate(
        float coord,
        nuint size,
        cudaTextureAddressMode mode,
        bool normalized,
        out bool isExtreme,
        out long extremeIndex)
    {
        double x = coord;
        isExtreme = false;
        extremeIndex = 0;
        if (double.IsNaN(x))
        {
            x = 0.0;
        }
        else if (double.IsInfinity(x))
        {
            if (mode is cudaTextureAddressMode.cudaAddressModeWrap or cudaTextureAddressMode.cudaAddressModeMirror)
            {
                x = 0.0;
            }
            else
            {
                isExtreme = true;
                extremeIndex = x < 0.0 ? -1L : (long)size;
                return 0.0;
            }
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
        in TexPlane plane,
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

        if (plane.ArrayEntry is { } arrayEntry && !arrayEntry.IsTexelMapped(x, y, z))
        {
            isResident = false;
            return 0.0f;
        }

        if (TryDecodeExtendedFloat(in plane, x, y, z, sRgb, out var extended))
        {
            return GetFloatComponent(extended, comp);
        }

        if (!TryReadSparseTexel(in plane, x, y, z, out var texel))
        {
            isResident = false;
            return 0.0f;
        }

        return DecodeTexel(texel, plane.ChannelDesc, texDesc.readMode, sRgb, comp);
    }

    private static bool TryDecodeExtendedFloat(
        in TexPlane plane,
        int x,
        int y,
        int z,
        bool sRgb,
        out float4 value)
    {
        var kind = plane.ChannelDesc.f;
        if (IsBlockCompressedKind(kind))
        {
            var sliceData = plane.Data + ((nuint)z * plane.SlicePitchBytes);
            value = BlockCompression.DecodeTexel(sliceData, plane.RowPitchBytes, kind, x, y, sRgb);
            return true;
        }

        if (kind == cudaChannelFormatKind.cudaChannelFormatKindUnsignedNormalized1010102)
        {
            var texel = plane.Data
                + ((nuint)z * plane.SlicePitchBytes)
                + ((nuint)y * plane.RowPitchBytes)
                + ((nuint)x * plane.ElementSize);
            value = BlockCompression.DecodePacked1010102(ReadU32(texel, 0));
            return true;
        }

        if (kind == cudaChannelFormatKind.cudaChannelFormatKindUnsigned8Packed444)
        {
            var texel = plane.Data
                + ((nuint)z * plane.SlicePitchBytes)
                + ((nuint)y * plane.RowPitchBytes)
                + ((nuint)x * plane.ElementSize);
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

    private static bool IsBlockCompressedKind(cudaChannelFormatKind kind) => kind switch
    {
        cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed1SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed2SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed3SRGB
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed4
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed5
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed5
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed6H
            or cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed6H
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7
            or cudaChannelFormatKind.cudaChannelFormatKindUnsignedBlockCompressed7SRGB => true,
        _ => false,
    };

    private static float GetFloatComponent(float4 value, int comp) => comp switch
    {
        0 => value.x,
        ChannelY => value.y,
        ChannelZ => value.z,
        _ => value.w,
    };

    private static uint ReadSingleRaw(
        in TexPlane plane,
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

        if (!TryReadSparseTexel(in plane, x, y, z, out var texel))
        {
            isResident = false;
            return 0U;
        }

        return DecodeRawComponent(texel, plane.ChannelDesc, comp);
    }

    private static T ReadAndPackFloat<T>(byte* texel, TextureObjectEntry entry, bool sRgb)
        where T : unmanaged
    {
        var c0 = 0.0f;
        var c1 = 0.0f;
        var c2 = 0.0f;
        var c3 = 0.0f;
        for (var comp = 0; comp < entry.ComponentCount; comp++)
        {
            var val = DecodeTexel(texel, entry.ChannelDesc, entry.TextureDesc.readMode, sRgb, comp);
            SetFloatComponent(comp, val, ref c0, ref c1, ref c2, ref c3);
        }

        return PackFloat<T>(entry.ComponentCount, c0, c1, c2, c3);
    }

    private static T ReadAndPackInt<T>(byte* texel, TextureObjectEntry entry, TexResultKind kind)
        where T : unmanaged
    {
        var c0 = 0U;
        var c1 = 0U;
        var c2 = 0U;
        var c3 = 0U;
        for (var comp = 0; comp < entry.ComponentCount; comp++)
        {
            var val = DecodeRawComponent(texel, entry.ChannelDesc, comp);
            SetRawComponent(comp, val, ref c0, ref c1, ref c2, ref c3);
        }

        return PackInt<T>(kind, entry.ComponentCount, c0, c1, c2, c3);
    }

    private static TexPlane GetLinearOrBasePlane(TextureObjectEntry entry, string paramName)
    {
        if (entry.ResourceDesc.resType == cudaResourceType.cudaResourceTypeLinear)
        {
            var linear = entry.ResourceDesc.res.linear;
            return new TexPlane(
                (byte*)linear.devPtr,
                arrayEntry: null,
                width: linear.sizeInBytes / entry.ElementSize,
                height: 1,
                slices: 1,
                rowPitchBytes: 0,
                slicePitchBytes: 0,
                elementSize: entry.ElementSize,
                componentCount: entry.ComponentCount,
                channelDesc: entry.ChannelDesc);
        }

        if (entry.ArrayEntry is { } arr)
        {
            return PlaneFromArray(arr);
        }

        if (entry.MipmappedEntry is { } mip)
        {
            return PlaneFromArray(mip.LevelEntries[0]);
        }

        throw new ArgumentException("Texture resource does not support tex1Dfetch.", paramName);
    }

    private static TexPlane GetBasePlane(TextureObjectEntry entry, string paramName)
    {
        if (entry.ResourceDesc.resType == cudaResourceType.cudaResourceTypePitch2D)
        {
            var pitch = entry.ResourceDesc.res.pitch2D;
            return new TexPlane(
                (byte*)pitch.devPtr,
                arrayEntry: null,
                width: pitch.width,
                height: pitch.height,
                slices: 1,
                rowPitchBytes: pitch.pitchInBytes,
                slicePitchBytes: 0,
                elementSize: entry.ElementSize,
                componentCount: entry.ComponentCount,
                channelDesc: entry.ChannelDesc);
        }

        if (entry.ArrayEntry is { } arr)
        {
            return PlaneFromArray(arr);
        }

        throw new ArgumentException("Texture resource is not a CUDA array or pitched 2D buffer.", paramName);
    }

    private static TexPlane PlaneFromArray(TextureArrayEntry arr) =>
        new(
            arr.Data,
            arr,
            arr.Width,
            arr.Height,
            arr.Slices,
            arr.RowPitchBytes,
            arr.SlicePitchBytes,
            arr.ElementSize,
            arr.ComponentCount,
            arr.Desc);

    private static TexResultKind ValidateReturnType<T>(TextureObjectEntry entry, string paramName)
        where T : unmanaged
    {
        var kind = GetResultKind(entry.ChannelDesc, entry.TextureDesc.readMode);
        if (!IsValidReturnType<T>(kind, entry.ComponentCount))
        {
            throw new ArgumentException("Generic return type does not match the texture channel format and read mode.", paramName);
        }

        return kind;
    }

    private static TexResultKind ValidateGatherReturnType<T>(TextureObjectEntry entry, string paramName)
        where T : unmanaged
    {
        var kind = GetResultKind(entry.ChannelDesc, entry.TextureDesc.readMode);
        if (!IsValidGatherReturnType<T>(kind))
        {
            throw new ArgumentException("Generic return type does not match the texture gather return type.", paramName);
        }

        return kind;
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

    private static bool IsValidReturnType<T>(TexResultKind kind, int componentCount)
        where T : unmanaged
    {
        return (kind, componentCount) switch
        {
            (TexResultKind.Float, ScalarComponents) => typeof(T) == typeof(float) || typeof(T) == typeof(float1),
            (TexResultKind.Float, PairComponents) => typeof(T) == typeof(float2),
            (TexResultKind.Float, QuadComponents) => typeof(T) == typeof(float4),
            (TexResultKind.SByte, ScalarComponents) => typeof(T) == typeof(sbyte) || typeof(T) == typeof(char1),
            (TexResultKind.SByte, PairComponents) => typeof(T) == typeof(char2),
            (TexResultKind.SByte, QuadComponents) => typeof(T) == typeof(char4),
            (TexResultKind.Byte, ScalarComponents) => typeof(T) == typeof(byte) || typeof(T) == typeof(uchar1),
            (TexResultKind.Byte, PairComponents) => typeof(T) == typeof(uchar2),
            (TexResultKind.Byte, QuadComponents) => typeof(T) == typeof(uchar4),
            (TexResultKind.Short, ScalarComponents) => typeof(T) == typeof(short) || typeof(T) == typeof(short1),
            (TexResultKind.Short, PairComponents) => typeof(T) == typeof(short2),
            (TexResultKind.Short, QuadComponents) => typeof(T) == typeof(short4),
            (TexResultKind.UShort, ScalarComponents) => typeof(T) == typeof(ushort) || typeof(T) == typeof(ushort1),
            (TexResultKind.UShort, PairComponents) => typeof(T) == typeof(ushort2),
            (TexResultKind.UShort, QuadComponents) => typeof(T) == typeof(ushort4),
            (TexResultKind.Int, ScalarComponents) => typeof(T) == typeof(int) || typeof(T) == typeof(int1),
            (TexResultKind.Int, PairComponents) => typeof(T) == typeof(int2),
            (TexResultKind.Int, QuadComponents) => typeof(T) == typeof(int4),
            (TexResultKind.UInt, ScalarComponents) => typeof(T) == typeof(uint) || typeof(T) == typeof(uint1),
            (TexResultKind.UInt, PairComponents) => typeof(T) == typeof(uint2),
            (TexResultKind.UInt, QuadComponents) => typeof(T) == typeof(uint4),
            _ => false,
        };
    }

    private static bool IsValidGatherReturnType<T>(TexResultKind kind)
        where T : unmanaged
    {
        return kind switch
        {
            TexResultKind.Float => typeof(T) == typeof(float4),
            TexResultKind.SByte => typeof(T) == typeof(char4),
            TexResultKind.Byte => typeof(T) == typeof(uchar4),
            TexResultKind.Short => typeof(T) == typeof(short4),
            TexResultKind.UShort => typeof(T) == typeof(ushort4),
            TexResultKind.Int => typeof(T) == typeof(int4),
            TexResultKind.UInt => typeof(T) == typeof(uint4),
            _ => false,
        };
    }

    private static T PackFloat<T>(int componentCount, float c0, float c1, float c2, float c3)
        where T : unmanaged
    {
        if (componentCount == ScalarComponents)
        {
            return PackSingle<float, T>(c0);
        }

        if (componentCount == PairComponents)
        {
            var v2 = new float2 { x = c0, y = c1 };
            return PackSingle<float2, T>(v2);
        }

        var v4 = new float4 { x = c0, y = c1, z = c2, w = c3 };
        return PackSingle<float4, T>(v4);
    }

    private static T PackInt<T>(TexResultKind kind, int componentCount, uint c0, uint c1, uint c2, uint c3)
        where T : unmanaged
    {
        if (componentCount == ScalarComponents)
        {
            return kind switch
            {
                TexResultKind.SByte => PackSingle<sbyte, T>(unchecked((sbyte)c0)),
                TexResultKind.Byte => PackSingle<byte, T>((byte)c0),
                TexResultKind.Short => PackSingle<short, T>(unchecked((short)c0)),
                TexResultKind.UShort => PackSingle<ushort, T>((ushort)c0),
                TexResultKind.Int => PackSingle<int, T>(unchecked((int)c0)),
                _ => PackSingle<uint, T>(c0),
            };
        }

        if (componentCount == PairComponents)
        {
            return kind switch
            {
                TexResultKind.SByte => PackSingle<char2, T>(new char2 { x = unchecked((sbyte)c0), y = unchecked((sbyte)c1) }),
                TexResultKind.Byte => PackSingle<uchar2, T>(new uchar2 { x = (byte)c0, y = (byte)c1 }),
                TexResultKind.Short => PackSingle<short2, T>(new short2 { x = unchecked((short)c0), y = unchecked((short)c1) }),
                TexResultKind.UShort => PackSingle<ushort2, T>(new ushort2 { x = (ushort)c0, y = (ushort)c1 }),
                TexResultKind.Int => PackSingle<int2, T>(new int2 { x = unchecked((int)c0), y = unchecked((int)c1) }),
                _ => PackSingle<uint2, T>(new uint2 { x = c0, y = c1 }),
            };
        }

        return kind switch
        {
            TexResultKind.SByte => PackSingle<char4, T>(new char4 { x = unchecked((sbyte)c0), y = unchecked((sbyte)c1), z = unchecked((sbyte)c2), w = unchecked((sbyte)c3) }),
            TexResultKind.Byte => PackSingle<uchar4, T>(new uchar4 { x = (byte)c0, y = (byte)c1, z = (byte)c2, w = (byte)c3 }),
            TexResultKind.Short => PackSingle<short4, T>(new short4 { x = unchecked((short)c0), y = unchecked((short)c1), z = unchecked((short)c2), w = unchecked((short)c3) }),
            TexResultKind.UShort => PackSingle<ushort4, T>(new ushort4 { x = (ushort)c0, y = (ushort)c1, z = (ushort)c2, w = (ushort)c3 }),
            TexResultKind.Int => PackSingle<int4, T>(new int4 { x = unchecked((int)c0), y = unchecked((int)c1), z = unchecked((int)c2), w = unchecked((int)c3) }),
            _ => PackSingle<uint4, T>(new uint4 { x = c0, y = c1, z = c2, w = c3 }),
        };
    }

    private static T PackSingle<TSource, T>(TSource value)
        where TSource : unmanaged
        where T : unmanaged =>
        Unsafe.BitCast<TSource, T>(value);

    private static void SetFloatComponent(int comp, float value, ref float c0, ref float c1, ref float c2, ref float c3)
    {
        switch (comp)
        {
            case 0:
                c0 = value;
                break;
            case ChannelY:
                c1 = value;
                break;
            case ChannelZ:
                c2 = value;
                break;
            default:
                c3 = value;
                break;
        }
    }

    private static void SetRawComponent(int comp, uint value, ref uint c0, ref uint c1, ref uint c2, ref uint c3)
    {
        switch (comp)
        {
            case 0:
                c0 = value;
                break;
            case ChannelY:
                c1 = value;
                break;
            case ChannelZ:
                c2 = value;
                break;
            default:
                c3 = value;
                break;
        }
    }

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
