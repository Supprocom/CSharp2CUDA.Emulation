namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    private const int Tf32DiscardedBits = 13;
    private const uint Tf32HalfStep = (1U << (Tf32DiscardedBits - 1)) - 1U;
    private const uint Tf32KeepMask = ~((1U << Tf32DiscardedBits) - 1U);

    /// <summary>Rounds a single-precision value to 10 fraction bits (nearest-even) in float representation.</summary>
    /// <remarks>
    /// <para>
    /// Result: within 1 ulp of TF32 (10 fraction bits); TF32's internal 32-bit layout is implementation-defined
    /// (PTX ISA 9.5 §5.2.3; CUDA Programming Guide 13.5 §5.4.11.2). PTX <c>cvt.rn.tf32.f32</c> (<c>sm_90+</c>) and
    /// CUDA Math API 13.5 <c>struct __nv_tf32(float)</c> round ties to even (<c>00001000 -&gt; 00000000</c>), whereas
    /// PTX <c>cvt.rna.tf32.f32</c> (<c>sm_80+</c>) rounds ties away from zero (<c>00001000 -&gt; 00002000</c>); this
    /// library follows <c>sm_90+</c> round-to-nearest-even.
    /// </para>
    /// <para>
    /// Source: PTX ISA 9.5 §§5.2.3, 9.7.10.24 (<c>cvt.{rna,rn}.tf32.f32</c>); CUDA Programming Guide 13.5 §5.4.11.2;
    /// CUDA Math API 13.5 §15.30 (<c>struct __nv_tf32</c>).
    /// </para>
    /// </remarks>
    [CudaName("__float_to_tf32")]
    public static float __float_to_tf32(float value)
    {
        if (!float.IsFinite(value))
        {
            return value;
        }

        var bits = BitConverter.SingleToUInt32Bits(value);
        var rounded = (bits + Tf32HalfStep + ((bits >> Tf32DiscardedBits) & 1U)) & Tf32KeepMask;
        return BitConverter.UInt32BitsToSingle(rounded);
    }
}
