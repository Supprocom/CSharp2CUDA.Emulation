namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Fetches an element at integer index <paramref name="x"/> from a linear-memory or array texture object.</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; normalized reads round once to <see langword="float"/>. For <see cref="cudaResourceType.cudaResourceTypeLinear"/>, <c>addressMode</c> is ignored and out-of-range indices return zero (following CUDA Runtime API 13.5 §6.35 and AMD HIP <c>ROCm/clr@0ac913e</c>, <c>hip_texture.cpp:189-190</c>, MIT, rather than archived CUDA Programming Guide 12.9.1 §10.8.1.1); for 1D array resources, out-of-range indices return zero when <c>addressMode[0]</c> is <see cref="cudaTextureAddressMode.cudaAddressModeBorder"/>, otherwise the nearest end element. Signed -128/-32768 clamping in normalized reads is also a package rule not documented by CUDA.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Texture Object API" (<c>tex1Dfetch</c>); CUDA Runtime API 13.5 §6.35; AMD HIP <c>ROCm/clr@0ac913e</c> <c>hip_texture.cpp:189-190</c> (MIT).</para>
    /// </remarks>
    [CudaName("tex1Dfetch")]
    public static T tex1Dfetch<T>(cudaTextureObject_t texObj, int x)
        where T : unmanaged =>
        TextureSampler.Fetch1D<T>(texObj, x);

    /// <summary>Fetches from a 1D texture object at coordinate <paramref name="x"/>.</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented formula with 9-bit fixed-point weights (8 fraction bits) rounded to nearest step, and the GPU's low-precision interpolation can differ in low bits. The weighted sum is exact and rounded once to <see langword="float"/> (ties to even). CUDA does not document whether point fetches round coordinates to 8 bits (this package uses <c>floor(c)</c> as written), the rounding tie, sum precision, NaN/infinity coordinate handling, or signed -128/-32768 clamping. Mipmapped resources use level 0 with bias and clamps applied. <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect (isotropic result).</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex1D</c>).</para>
    /// </remarks>
    [CudaName("tex1D")]
    public static T tex1D<T>(cudaTextureObject_t texObj, float x)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim1D, new TextureSampler.TexCoords(x, 0.0f, 0.0f, 0), hasLevel: false, 0.0f, out _);

    /// <summary>Fetches from a 2D array or pitched 2D texture object at coordinates (<paramref name="x"/>, <paramref name="y"/>).</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented formula with 9-bit fixed-point weights (8 fraction bits) rounded to nearest step, and the GPU's low-precision interpolation can differ in low bits. The weighted sum is exact and rounded once to <see langword="float"/> (ties to even). CUDA does not document point-coordinate quantization, rounding ties, sum precision, NaN/infinity coordinate handling, or signed -128/-32768 clamping. Mipmapped resources use level 0 with bias and clamps applied. <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect (isotropic result).</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex2D</c>).</para>
    /// </remarks>
    [CudaName("tex2D")]
    public static T tex2D<T>(cudaTextureObject_t texObj, float x, float y)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2D, new TextureSampler.TexCoords(x, y, 0.0f, 0), hasLevel: false, 0.0f, out _);

    /// <summary>Fetches from a 2D array or pitched 2D texture object and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented formula with 9-bit fixed-point weights (8 fraction bits) rounded to nearest step, and the GPU's low-precision interpolation can differ in low bits. Non-sparse arrays are wholly in memory so <paramref name="isResident"/> is always <see langword="true"/>. CUDA does not document point-coordinate quantization, rounding ties, sum precision, NaN/infinity coordinates, or signed -128/-32768 clamping.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex2D</c>).</para>
    /// </remarks>
    [CudaName("tex2D")]
    public static T tex2D<T>(cudaTextureObject_t texObj, float x, float y, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2D, new TextureSampler.TexCoords(x, y, 0.0f, 0), hasLevel: false, 0.0f, out isResident);

    /// <summary>Gathers component 0 of the four texels used for bilinear filtering at (<paramref name="x"/>, <paramref name="y"/>).</summary>
    /// <remarks>
    /// <para>Result: exact component values from the four texels selected using the 8-bit rounded bilinear indices <c>(i, j)</c>, regardless of <c>filterMode</c>, returned in the order <c>(i, j+1), (i+1, j+1), (i+1, j), (i, j)</c> (each resolved through the address mode). Requires a 2D array created with <see cref="cudaArrayTextureGather"/> and a 4-component return vector matching the scalar result type. CUDA does not document the return component order; this matches Direct3D and OpenGL gather order.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" (<c>tex2Dgather</c>); Direct3D/OpenGL gather component ordering.</para>
    /// </remarks>
    [CudaName("tex2Dgather")]
    public static T tex2Dgather<T>(cudaTextureObject_t texObj, float x, float y)
        where T : unmanaged =>
        TextureSampler.Gather2D<T>(texObj, x, y, 0, out _);

    /// <summary>Gathers component <paramref name="comp"/> of the four texels used for bilinear filtering at (<paramref name="x"/>, <paramref name="y"/>).</summary>
    /// <remarks>
    /// <para>Result: exact component values from the four texels selected using the 8-bit rounded bilinear indices <c>(i, j)</c>, regardless of <c>filterMode</c>, returned in the order <c>(i, j+1), (i+1, j+1), (i+1, j), (i, j)</c> (each resolved through the address mode). Requires a 2D array created with <see cref="cudaArrayTextureGather"/> and a 4-component return vector matching the scalar result type. CUDA does not document the return component order; this matches Direct3D and OpenGL gather order.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" (<c>tex2Dgather</c>); Direct3D/OpenGL gather component ordering.</para>
    /// </remarks>
    [CudaName("tex2Dgather")]
    public static T tex2Dgather<T>(cudaTextureObject_t texObj, float x, float y, int comp)
        where T : unmanaged =>
        TextureSampler.Gather2D<T>(texObj, x, y, comp, out _);

    /// <summary>Gathers component 0 of the four bilinear-neighborhood texels and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: exact component values returned in the order <c>(i, j+1), (i+1, j+1), (i+1, j), (i, j)</c>, using the 8-bit rounded bilinear indices regardless of <c>filterMode</c>. Non-sparse arrays are wholly in memory so <paramref name="isResident"/> is always <see langword="true"/>. CUDA does not document the return component order; this matches Direct3D and OpenGL gather order.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" (<c>tex2Dgather</c>); Direct3D/OpenGL gather component ordering.</para>
    /// </remarks>
    [CudaName("tex2Dgather")]
    public static T tex2Dgather<T>(cudaTextureObject_t texObj, float x, float y, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Gather2D<T>(texObj, x, y, 0, out isResident);

    /// <summary>Gathers component <paramref name="comp"/> of the four bilinear-neighborhood texels and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: exact component values returned in the order <c>(i, j+1), (i+1, j+1), (i+1, j), (i, j)</c>, using the 8-bit rounded bilinear indices regardless of <c>filterMode</c>. Non-sparse arrays are wholly in memory so <paramref name="isResident"/> is always <see langword="true"/>. CUDA does not document the return component order; this matches Direct3D and OpenGL gather order.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" (<c>tex2Dgather</c>); Direct3D/OpenGL gather component ordering.</para>
    /// </remarks>
    [CudaName("tex2Dgather")]
    public static T tex2Dgather<T>(cudaTextureObject_t texObj, float x, float y, out bool isResident, int comp)
        where T : unmanaged =>
        TextureSampler.Gather2D<T>(texObj, x, y, comp, out isResident);

    /// <summary>Fetches from a 3D texture object at coordinates (<paramref name="x"/>, <paramref name="y"/>, <paramref name="z"/>).</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented formula with 9-bit fixed-point weights (8 fraction bits) rounded to nearest step, and the GPU's low-precision interpolation can differ in low bits. The weighted sum is exact and rounded once to <see langword="float"/> (ties to even). CUDA does not document point-coordinate quantization, rounding ties, sum precision, NaN/infinity coordinates, or signed -128/-32768 clamping. Mipmapped resources use level 0 with bias and clamps applied. <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect (isotropic result).</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex3D</c>).</para>
    /// </remarks>
    [CudaName("tex3D")]
    public static T tex3D<T>(cudaTextureObject_t texObj, float x, float y, float z)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim3D, new TextureSampler.TexCoords(x, y, z, 0), hasLevel: false, 0.0f, out _);

    /// <summary>Fetches from a 3D texture object and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented formula with 9-bit fixed-point weights (8 fraction bits) rounded to nearest step, and the GPU's low-precision interpolation can differ in low bits. Non-sparse arrays are wholly in memory so <paramref name="isResident"/> is always <see langword="true"/>. CUDA does not document point-coordinate quantization, rounding ties, sum precision, NaN/infinity coordinates, or signed -128/-32768 clamping.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex3D</c>).</para>
    /// </remarks>
    [CudaName("tex3D")]
    public static T tex3D<T>(cudaTextureObject_t texObj, float x, float y, float z, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim3D, new TextureSampler.TexCoords(x, y, z, 0), hasLevel: false, 0.0f, out isResident);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 1D texture object at coordinate <paramref name="x"/>.</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented 1D formula within a single layer and the GPU's low-precision interpolation can differ in low bits. Filtering never crosses layers. Out-of-range layer indices are clamped to <c>[0, layers - 1]</c> (not documented by CUDA). Mipmapped resources use level 0 with bias and clamps applied.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex1DLayered</c>).</para>
    /// </remarks>
    [CudaName("tex1DLayered")]
    public static T tex1DLayered<T>(cudaTextureObject_t texObj, float x, int layer)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim1DLayered, new TextureSampler.TexCoords(x, 0.0f, 0.0f, layer), hasLevel: false, 0.0f, out _);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 2D texture object at coordinates (<paramref name="x"/>, <paramref name="y"/>).</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented 2D formula within a single layer and the GPU's low-precision interpolation can differ in low bits. Filtering never crosses layers. Out-of-range layer indices are clamped to <c>[0, layers - 1]</c> (not documented by CUDA). Mipmapped resources use level 0 with bias and clamps applied.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex2DLayered</c>).</para>
    /// </remarks>
    [CudaName("tex2DLayered")]
    public static T tex2DLayered<T>(cudaTextureObject_t texObj, float x, float y, int layer)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2DLayered, new TextureSampler.TexCoords(x, y, 0.0f, layer), hasLevel: false, 0.0f, out _);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 2D texture object and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode; linear filtering follows CUDA's documented 2D formula within a single layer and the GPU's low-precision interpolation can differ in low bits. Non-sparse arrays are wholly in memory so <paramref name="isResident"/> is always <see langword="true"/>. Out-of-range layer indices are clamped to <c>[0, layers - 1]</c> (not documented by CUDA).</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Linear Filtering" (<c>tex2DLayered</c>).</para>
    /// </remarks>
    [CudaName("tex2DLayered")]
    public static T tex2DLayered<T>(cudaTextureObject_t texObj, float x, float y, int layer, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2DLayered, new TextureSampler.TexCoords(x, y, 0.0f, layer), hasLevel: false, 0.0f, out isResident);

    /// <summary>Fetches from a cubemap texture object along direction (<paramref name="x"/>, <paramref name="y"/>, <paramref name="z"/>).</summary>
    /// <remarks>
    /// <para>Result: follows CUDA's published cube face table with exact rational projection <c>(s/m + 1)/2</c>, <c>(t/m + 1)/2</c> before 8-bit filter quantization; exact for point fetches in <see cref="cudaTextureReadMode.cudaReadModeElementType"/> mode, and the GPU's low-precision linear interpolation can differ in low bits. Tie order is <c>x</c>, then <c>y</c>, then <c>z</c>, and <c>(0, 0, 0)</c> maps to face 0 at <c>(0.5, 0.5)</c>; CUDA does not document ties or zero vectors, and Vulkan 1.4 (<c>Vulkan-Docs@768c9c7</c>, CC-BY-4.0, <c>textures.adoc:1425-1429</c>) recommends <c>r_z &gt; r_y &gt; r_x</c> while permitting any deterministic rule. When <c>seamlessCubemap</c> is non-zero, address modes are ignored: point fetches clamp inside the face, one-edge overflow samples the neighboring face via the edge texel's center direction, and two-edge corner overflow takes the exact mean of the three meeting texels (CUDA documents no seamless formula). Mipmapped resources use level 0 with bias and clamps applied.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Cubemap Textures" (<c>texCubemap</c>); Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1425-1429</c> (CC-BY-4.0).</para>
    /// </remarks>
    [CudaName("texCubemap")]
    public static T texCubemap<T>(cudaTextureObject_t texObj, float x, float y, float z)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Cubemap, new TextureSampler.TexCoords(x, y, z, 0), hasLevel: false, 0.0f, out _);

    /// <summary>Fetches from cube layer <paramref name="layer"/> of a layered cubemap texture object along direction (<paramref name="x"/>, <paramref name="y"/>, <paramref name="z"/>).</summary>
    /// <remarks>
    /// <para>Result: cube <paramref name="layer"/> (clamped to available cubes) uses array layers <c>6 * layer .. 6 * layer + 5</c> and follows the same cube face selection, exact projection, tie order (<c>x</c>, then <c>y</c>, then <c>z</c>; Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1425-1429</c> recommends <c>r_z &gt; r_y &gt; r_x</c>), <c>(0, 0, 0)</c> rule, and seamless filtering rules as <see cref="texCubemap{T}"/>. Out-of-range layer clamping and seamless filtering formulas are package rules not documented by CUDA.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Cubemap Textures" (<c>texCubemapLayered</c>); Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1425-1429</c> (CC-BY-4.0).</para>
    /// </remarks>
    [CudaName("texCubemapLayered")]
    public static T texCubemapLayered<T>(cudaTextureObject_t texObj, float x, float y, float z, int layer)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.CubemapLayered, new TextureSampler.TexCoords(x, y, z, layer), hasLevel: false, 0.0f, out _);
}
