using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Fixed-size four-element array of <see cref="float"/> border color components for <see cref="cudaTextureDesc.borderColor"/>.</summary>
/// <remarks>
/// <para>Result: exact 4-element sequential layout indexed by 0, 1, 2, or 3.</para>
/// <para>Source: CUDA Runtime API, "Data types used by CUDA Runtime", <c>cudaTextureDesc::borderColor</c>.</para>
/// </remarks>
[StructLayout(LayoutKind.Sequential)]
public struct cudaTextureBorderColor4 : IEquatable<cudaTextureBorderColor4>
{
    // UGG override: UGG7001
    // Why: these are the fixed zero-based element indices (r, g, b, a) of CUDA's 4-element borderColor array.
    private const int
        IndexR = 0,
        IndexG = 1,
        IndexB = 2,
        IndexA = 3;

    private float _e0;
    private float _e1;
    private float _e2;
    private float _e3;

    /// <summary>Gets or sets border color component <paramref name="index"/> (0, 1, 2, or 3).</summary>
    public float this[int index]
    {
        readonly get => index switch
        {
            IndexR => _e0,
            IndexG => _e1,
            IndexB => _e2,
            IndexA => _e3,
            _ => throw new ArgumentOutOfRangeException(nameof(index)),
        };

        set
        {
            switch (index)
            {
                case IndexR:
                    _e0 = value;
                    break;
                case IndexG:
                    _e1 = value;
                    break;
                case IndexB:
                    _e2 = value;
                    break;
                case IndexA:
                    _e3 = value;
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(index));
            }
        }
    }

    /// <summary>Returns <see langword="true"/> when all four components are equal.</summary>
    public static bool operator ==(cudaTextureBorderColor4 left, cudaTextureBorderColor4 right) => left.Equals(right);

    /// <summary>Returns <see langword="true"/> when any component differs.</summary>
    public static bool operator !=(cudaTextureBorderColor4 left, cudaTextureBorderColor4 right) => !left.Equals(right);

    /// <inheritdoc/>
    public readonly bool Equals(cudaTextureBorderColor4 other) =>
        _e0.Equals(other._e0) && _e1.Equals(other._e1) && _e2.Equals(other._e2) && _e3.Equals(other._e3);

    /// <inheritdoc/>
    public readonly override bool Equals(object? obj) => obj is cudaTextureBorderColor4 other && Equals(other);

    /// <inheritdoc/>
    public readonly override int GetHashCode() => HashCode.Combine(_e0, _e1, _e2, _e3);
}
