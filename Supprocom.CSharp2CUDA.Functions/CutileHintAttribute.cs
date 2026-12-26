namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Declares CUDA Tile's <c>[[cutile::hint(arch, ...)]]</c> metadata attribute on a tile kernel or program entity.</summary>
/// <remarks>
/// <para>
/// This attribute carries compiler optimization metadata only and has no runtime behavioral effect.
/// Properties left at <c>0</c> are treated as unspecified; non-zero values are validated against the documented ranges.
/// </para>
/// <para>Result: exact (metadata only; no runtime effect).</para>
/// <para>Source: CUDA Tile C++ API Reference v13.5, "Optimization Hints" (<c>cutile::hint</c>).</para>
/// </remarks>
[CudaName("cutile::hint")]
[AttributeUsage(
    AttributeTargets.Method
    | AttributeTargets.Class
    | AttributeTargets.Struct
    | AttributeTargets.Property
    | AttributeTargets.Field
    | AttributeTargets.Parameter,
    AllowMultiple = true)]
public sealed class CutileHintAttribute : Attribute
{
    // UGG override: UGG7001
    // Why: these are the fixed documented upper bounds for cutile::hint options in CUDA Tile C++ API Reference v13.5.
    private const int
        MaxCtaInCga = 16,
        MaxOccupancy = 32,
        MaxWorkerWarpsPerCta = 32,
        MaxLatency = 10;

    private int _numCtaInCga;
    private int _occupancy;
    private int _numWorkerWarpsPerCta;
    private int _latency;

    /// <summary>Initializes a <c>cutile::hint</c> attribute targeting the given architecture identifier.</summary>
    /// <param name="arch">The target SM architecture number (or <c>0</c> for any architecture).</param>
    /// <remarks>
    /// <para>Result: exact (metadata only).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, "Optimization Hints".</para>
    /// </remarks>
    public CutileHintAttribute(int arch)
    {
        Arch = arch;
        AllowTma = true;
    }

    /// <summary>Gets the target architecture identifier (<c>0</c> applies to all architectures).</summary>
    public int Arch { get; }

    /// <summary>Gets or sets the suggested number of CTAs per CGA (cluster): <c>0</c> (unset) or one of 1, 2, 4, 8, 16.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the value is not 0, 1, 2, 4, 8, or 16.</exception>
    public int NumCtaInCga
    {
        get => _numCtaInCga;
        set
        {
            if (value is not (0 or 1 or 2 or 4 or 8 or MaxCtaInCga))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(value),
                    value,
                    "num_cta_in_cga must be 0 (unset) or one of 1, 2, 4, 8, 16.");
            }

            _numCtaInCga = value;
        }
    }

    /// <summary>Gets or sets the occupancy target: <c>0</c> (unset) or a value in <c>[1, 32]</c>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the value is outside <c>0..32</c>.</exception>
    public int Occupancy
    {
        get => _occupancy;
        set
        {
            if (value is < 0 or > MaxOccupancy)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(value),
                    value,
                    "occupancy must be 0 (unset) or in the range 1..32.");
            }

            _occupancy = value;
        }
    }

    /// <summary>Gets or sets the suggested worker warps per CTA: <c>0</c> (unset) or a power of two in <c>[1, 32]</c>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the value is not 0 or a power of two in 1..32.</exception>
    public int NumWorkerWarpsPerCta
    {
        get => _numWorkerWarpsPerCta;
        set
        {
            if (value != 0 && (value < 1 || value > MaxWorkerWarpsPerCta || (value & (value - 1)) != 0))
            {
                throw new ArgumentOutOfRangeException(
                    nameof(value),
                    value,
                    "num_worker_warps_per_cta must be 0 (unset) or a power of two in 1..32.");
            }

            _numWorkerWarpsPerCta = value;
        }
    }

    /// <summary>Gets or sets the pipeline latency hint: <c>0</c> (unset) or a value in <c>[1, 10]</c>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the value is outside <c>0..10</c>.</exception>
    public int Latency
    {
        get => _latency;
        set
        {
            if (value is < 0 or > MaxLatency)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(value),
                    value,
                    "latency must be 0 (unset) or in the range 1..10.");
            }

            _latency = value;
        }
    }

    /// <summary>Gets or sets whether Tensor Memory Accelerator (TMA) use is permitted (defaults to <see langword="true"/>).</summary>
    public bool AllowTma { get; set; }
}
