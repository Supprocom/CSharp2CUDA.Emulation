namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>Fetches from a 1D texture object at coordinate <paramref name="x"/> with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: follows CUDA's documented texel filter formula with the package's mipmap rules: <c>L = level + mipmapLevelBias</c> (NaN treated as 0), clamped to <c>[minMipmapLevelClamp, maxMipmapLevelClamp]</c> and then <c>[0, levels - 1]</c>; point mipmap mode chooses <c>floor(L + 0.5)</c>, linear mipmap mode blends 8-bit rounded levels in one exact sum with the texel filter rounded once to <see langword="float"/>. Non-mipmapped resources ignore <paramref name="level"/>. <c>sRGB</c> applies the IEC 61966-2-1 curve to <c>x, y, z</c> of unsigned 8-bit normalized reads before filtering (<c>w</c> stays <c>v/255</c>). <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect (isotropic result; no public GPU anisotropy formula exists, and OpenGL <c>EXT_texture_filter_anisotropic</c> leaves it implementation-defined). CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex1DLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex1DLod")]
    public static T tex1DLod<T>(cudaTextureObject_t texObj, float x, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim1D, new TextureSampler.TexCoords(x, 0.0f, 0.0f, 0), hasLevel: true, level, out _);

    /// <summary>Fetches from a 1D texture object at coordinate <paramref name="x"/> with level of detail derived from gradients <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: computes <c>L = 0.5 * log2(max((dx * width)^2, (dy * width)^2))</c> in <see langword="double"/> using <see cref="log2(double)"/> (zero gradients select the lowest allowed level), then applies the package's mipmap bias, clamp, filtering, sRGB, and isotropic rules. Non-mipmapped resources ignore gradients. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex1DGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex1DGrad")]
    public static T tex1DGrad<T>(cudaTextureObject_t texObj, float x, float dx, float dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim1D, new TextureSampler.TexCoords(x, 0.0f, 0.0f, 0), new float4 { x = dx }, new float4 { x = dy }, out _);

    /// <summary>Fetches from a 2D texture object at (<paramref name="x"/>, <paramref name="y"/>) with level of detail derived from gradients <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: computes <c>L = 0.5 * log2(max(sum((dx * size)^2), sum((dy * size)^2)))</c> in <see langword="double"/> using <see cref="log2(double)"/> (zero gradients select the lowest allowed level), then applies the package's mipmap bias, clamp, filtering, sRGB, and isotropic rules. Non-mipmapped resources ignore gradients. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DGrad")]
    public static T tex2DGrad<T>(cudaTextureObject_t texObj, float x, float y, float2 dx, float2 dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim2D, new TextureSampler.TexCoords(x, y, 0.0f, 0), new float4 { x = dx.x, y = dx.y }, new float4 { x = dy.x, y = dy.y }, out _);

    /// <summary>Fetches from a 2D texture object with gradients and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: identical to <see cref="tex2DGrad{T}(cudaTextureObject_t, float, float, float2, float2)"/>; non-sparse arrays always set <paramref name="isResident"/> to <see langword="true"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DGrad")]
    public static T tex2DGrad<T>(cudaTextureObject_t texObj, float x, float y, float2 dx, float2 dy, out bool isResident)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim2D, new TextureSampler.TexCoords(x, y, 0.0f, 0), new float4 { x = dx.x, y = dx.y }, new float4 { x = dy.x, y = dy.y }, out isResident);

    /// <summary>Fetches from a 2D texture object at (<paramref name="x"/>, <paramref name="y"/>) with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the package's mipmap bias, clamp, point/8-bit-linear level blending (combined with the texel filter in one exact sum rounded once to <see langword="float"/>), sRGB (IEC 61966-2-1 on <c>x, y, z</c> of unsigned 8-bit normalized reads), and isotropic rules. Non-mipmapped resources ignore <paramref name="level"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DLod")]
    public static T tex2DLod<T>(cudaTextureObject_t texObj, float x, float y, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2D, new TextureSampler.TexCoords(x, y, 0.0f, 0), hasLevel: true, level, out _);

    /// <summary>Fetches from a 2D texture object with explicit mipmap <paramref name="level"/> and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: identical to <see cref="tex2DLod{T}(cudaTextureObject_t, float, float, float)"/>; non-sparse arrays always set <paramref name="isResident"/> to <see langword="true"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DLod")]
    public static T tex2DLod<T>(cudaTextureObject_t texObj, float x, float y, float level, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2D, new TextureSampler.TexCoords(x, y, 0.0f, 0), hasLevel: true, level, out isResident);

    /// <summary>Fetches from a 3D texture object at (<paramref name="x"/>, <paramref name="y"/>, <paramref name="z"/>) with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the package's mipmap bias, clamp, point/8-bit-linear level blending (combined with the texel filter in one exact sum rounded once to <see langword="float"/>), sRGB, and isotropic rules. Non-mipmapped resources ignore <paramref name="level"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex3DLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex3DLod")]
    public static T tex3DLod<T>(cudaTextureObject_t texObj, float x, float y, float z, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim3D, new TextureSampler.TexCoords(x, y, z, 0), hasLevel: true, level, out _);

    /// <summary>Fetches from a 3D texture object with explicit mipmap <paramref name="level"/> and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: identical to <see cref="tex3DLod{T}(cudaTextureObject_t, float, float, float, float)"/>; non-sparse arrays always set <paramref name="isResident"/> to <see langword="true"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex3DLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex3DLod")]
    public static T tex3DLod<T>(cudaTextureObject_t texObj, float x, float y, float z, float level, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim3D, new TextureSampler.TexCoords(x, y, z, 0), hasLevel: true, level, out isResident);

    /// <summary>Fetches from a 3D texture object with level of detail derived from the <c>x, y, z</c> components of <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: computes <c>L = 0.5 * log2(max(sum((dx * size)^2), sum((dy * size)^2)))</c> in <see langword="double"/> using <see cref="log2(double)"/> (zero gradients select the lowest allowed level), then applies the package's mipmap, sRGB, and isotropic rules. Non-mipmapped resources ignore gradients. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex3DGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex3DGrad")]
    public static T tex3DGrad<T>(cudaTextureObject_t texObj, float x, float y, float z, float4 dx, float4 dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim3D, new TextureSampler.TexCoords(x, y, z, 0), dx, dy, out _);

    /// <summary>Fetches from a 3D texture object with gradients and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: identical to <see cref="tex3DGrad{T}(cudaTextureObject_t, float, float, float, float4, float4)"/>; non-sparse arrays always set <paramref name="isResident"/> to <see langword="true"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex3DGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex3DGrad")]
    public static T tex3DGrad<T>(cudaTextureObject_t texObj, float x, float y, float z, float4 dx, float4 dy, out bool isResident)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim3D, new TextureSampler.TexCoords(x, y, z, 0), dx, dy, out isResident);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 1D texture object with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the package's single-layer clamped addressing, mipmap bias/clamp/filtering (one exact sum rounded once to <see langword="float"/>), sRGB, and isotropic rules. Non-mipmapped resources ignore <paramref name="level"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex1DLayeredLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex1DLayeredLod")]
    public static T tex1DLayeredLod<T>(cudaTextureObject_t texObj, float x, int layer, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim1DLayered, new TextureSampler.TexCoords(x, 0.0f, 0.0f, layer), hasLevel: true, level, out _);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 1D texture object with level of detail derived from gradients <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: computes <c>L = 0.5 * log2(max((dx * width)^2, (dy * width)^2))</c> in <see langword="double"/> using <see cref="log2(double)"/> (zero gradients select the lowest allowed level), then applies the package's single-layer, mipmap, sRGB, and isotropic rules. Non-mipmapped resources ignore gradients. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex1DLayeredGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex1DLayeredGrad")]
    public static T tex1DLayeredGrad<T>(cudaTextureObject_t texObj, float x, int layer, float dx, float dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim1DLayered, new TextureSampler.TexCoords(x, 0.0f, 0.0f, layer), new float4 { x = dx }, new float4 { x = dy }, out _);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 2D texture object with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the package's single-layer clamped addressing, mipmap bias/clamp/filtering (one exact sum rounded once to <see langword="float"/>), sRGB, and isotropic rules. Non-mipmapped resources ignore <paramref name="level"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DLayeredLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DLayeredLod")]
    public static T tex2DLayeredLod<T>(cudaTextureObject_t texObj, float x, float y, int layer, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2DLayered, new TextureSampler.TexCoords(x, y, 0.0f, layer), hasLevel: true, level, out _);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 2D texture object with explicit mipmap <paramref name="level"/> and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: identical to <see cref="tex2DLayeredLod{T}(cudaTextureObject_t, float, float, int, float)"/>; non-sparse arrays always set <paramref name="isResident"/> to <see langword="true"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DLayeredLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DLayeredLod")]
    public static T tex2DLayeredLod<T>(cudaTextureObject_t texObj, float x, float y, int layer, float level, out bool isResident)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Dim2DLayered, new TextureSampler.TexCoords(x, y, 0.0f, layer), hasLevel: true, level, out isResident);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 2D texture object with level of detail derived from gradients <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: computes <c>L = 0.5 * log2(max(sum((dx * size)^2), sum((dy * size)^2)))</c> in <see langword="double"/> using <see cref="log2(double)"/> (zero gradients select the lowest allowed level), then applies the package's single-layer, mipmap, sRGB, and isotropic rules. Non-mipmapped resources ignore gradients. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DLayeredGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DLayeredGrad")]
    public static T tex2DLayeredGrad<T>(cudaTextureObject_t texObj, float x, float y, int layer, float2 dx, float2 dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim2DLayered, new TextureSampler.TexCoords(x, y, 0.0f, layer), new float4 { x = dx.x, y = dx.y }, new float4 { x = dy.x, y = dy.y }, out _);

    /// <summary>Fetches from layer <paramref name="layer"/> of a layered 2D texture object with gradients and reports residency in <paramref name="isResident"/>.</summary>
    /// <remarks>
    /// <para>Result: identical to <see cref="tex2DLayeredGrad{T}(cudaTextureObject_t, float, float, int, float2, float2)"/>; non-sparse arrays always set <paramref name="isResident"/> to <see langword="true"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>tex2DLayeredGrad</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("tex2DLayeredGrad")]
    public static T tex2DLayeredGrad<T>(cudaTextureObject_t texObj, float x, float y, int layer, float2 dx, float2 dy, out bool isResident)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Dim2DLayered, new TextureSampler.TexCoords(x, y, 0.0f, layer), new float4 { x = dx.x, y = dx.y }, new float4 { x = dy.x, y = dy.y }, out isResident);

    /// <summary>Fetches from a cubemap texture object with level of detail derived from the <c>x, y, z</c> components of <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: selects the face using the same rules as <see cref="texCubemap{T}"/> (tie order <c>x</c>, then <c>y</c>, then <c>z</c>; Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1425-1429</c> recommends <c>r_z &gt; r_y &gt; r_x</c>), projects the <c>s, t</c> gradient components divided by <c>2 * m</c> omitting the derivative of <c>m</c>, and computes <c>L = 0.5 * log2(max(sum((p_x * width)^2), sum((p_y * width)^2)))</c> via <see cref="log2(double)"/>. Vulkan 1.4 (<c>Vulkan-Docs@768c9c7</c>, CC-BY-4.0, <c>textures.adoc:1501-1555</c>) quotient rule includes the major-axis derivative <c>∂r_c/∂x, ∂r_c/∂y</c>; omitting it is this package's documented rule. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>texCubemapGrad</c>); Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1425-1429,1501-1555</c> (CC-BY-4.0); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("texCubemapGrad")]
    public static T texCubemapGrad<T>(cudaTextureObject_t texObj, float x, float y, float z, float4 dx, float4 dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.Cubemap, new TextureSampler.TexCoords(x, y, z, 0), dx, dy, out _);

    /// <summary>Fetches from a cubemap texture object with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the face selection rules of <see cref="texCubemap{T}"/> together with the package's mipmap bias/clamp/filtering (one exact sum rounded once to <see langword="float"/>), sRGB, and isotropic rules. Non-mipmapped resources ignore <paramref name="level"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>texCubemapLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("texCubemapLod")]
    public static T texCubemapLod<T>(cudaTextureObject_t texObj, float x, float y, float z, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.Cubemap, new TextureSampler.TexCoords(x, y, z, 0), hasLevel: true, level, out _);

    /// <summary>Fetches from cube layer <paramref name="layer"/> of a layered cubemap texture object with level of detail derived from <paramref name="dx"/> and <paramref name="dy"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the clamped cube layer rules of <see cref="texCubemapLayered{T}"/> and the gradient level formula of <see cref="texCubemapGrad{T}"/> (omitting the derivative of <c>m</c>; Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1501-1555</c> quotient rule includes <c>∂r_c/∂x, ∂r_c/∂y</c>). Non-mipmapped resources ignore gradients. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>texCubemapLayeredGrad</c>); Vulkan 1.4 <c>Vulkan-Docs@768c9c7</c> <c>textures.adoc:1425-1429,1501-1555</c> (CC-BY-4.0); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("texCubemapLayeredGrad")]
    public static T texCubemapLayeredGrad<T>(cudaTextureObject_t texObj, float x, float y, float z, int layer, float4 dx, float4 dy)
        where T : unmanaged =>
        TextureSampler.SampleWithGrad<T>(texObj, TextureSampler.TexDimension.CubemapLayered, new TextureSampler.TexCoords(x, y, z, layer), dx, dy, out _);

    /// <summary>Fetches from cube layer <paramref name="layer"/> of a layered cubemap texture object with explicit mipmap <paramref name="level"/>.</summary>
    /// <remarks>
    /// <para>Result: applies the clamped cube layer rules of <see cref="texCubemapLayered{T}"/> together with the package's mipmap bias/clamp/filtering (one exact sum rounded once to <see langword="float"/>), sRGB, and isotropic rules. Non-mipmapped resources ignore <paramref name="level"/>. CUDA documents the descriptor fields, not the level formula, anisotropic result, or sRGB curve; <c>maxAnisotropy</c> and <c>disableTrilinearOptimization</c> have no effect.</para>
    /// <para>Source: CUDA Programming Guide, "Texture Fetching" and "Mipmaps" (<c>texCubemapLayeredLod</c>); IEC 61966-2-1.</para>
    /// </remarks>
    [CudaName("texCubemapLayeredLod")]
    public static T texCubemapLayeredLod<T>(cudaTextureObject_t texObj, float x, float y, float z, int layer, float level)
        where T : unmanaged =>
        TextureSampler.Sample<T>(texObj, TextureSampler.TexDimension.CubemapLayered, new TextureSampler.TexCoords(x, y, z, layer), hasLevel: true, level, out _);
}
