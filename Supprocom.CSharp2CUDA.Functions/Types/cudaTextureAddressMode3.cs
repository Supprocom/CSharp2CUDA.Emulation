using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Fixed-size three-element array of <see cref="cudaTextureAddressMode"/> values for <see cref="cudaTextureDesc.addressMode"/>.</summary>
/// <remarks>
/// <para>Result: exact 3-element sequential layout indexed by 0, 1, or 2.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaTextureDesc::addressMode</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaTextureAddressMode3
{
    private const int
        IndexX = 0,
        IndexY = 1,
        IndexZ = 2;

    private cudaTextureAddressMode _e0;
    private cudaTextureAddressMode _e1;
    private cudaTextureAddressMode _e2;

    /// <summary>Gets or sets the addressing mode along dimension <paramref name="index"/> (0, 1, or 2).</summary>
    public cudaTextureAddressMode this[int index]
    {
        readonly get => index switch
        {
            IndexX => _e0,
            IndexY => _e1,
            IndexZ => _e2,
            _ => throw new ArgumentOutOfRangeException(nameof(index)),
        };

        set
        {
            switch (index)
            {
                case IndexX:
                    _e0 = value;
                    break;
                case IndexY:
                    _e1 = value;
                    break;
                case IndexZ:
                    _e2 = value;
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(index));
            }
        }
    }
}
