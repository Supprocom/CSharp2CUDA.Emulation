namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>Host-created conditional handle updated on the device via <see cref="CudaCalls.cudaGraphSetConditional"/>.</summary>
/// <remarks>
/// <para>
/// In CUDA Programming Guide 13.5 §4.2.4.1, a conditional handle created without <c>cudaGraphCondAssignDefault</c>
/// has an undefined value at the start of graph execution. This host object assigns <c>defaultValue</c>
/// (deterministically <c>0</c> when omitted) on construction and reapplies it before each execution of any
/// <see cref="cudaGraphExec_t"/> associated with this handle; callers must not rely on persistence across executions.
/// </para>
/// <para>Result: exact device update semantics; deterministic default initialization documented against PG 13.5 §4.2.4.1.</para>
/// <para>Source: CUDA Programming Guide 13.5, §4.2.4.1 "Conditional Graph Nodes"; CUDA Runtime API 13.5, <c>cudaGraphConditionalHandle</c>.</para>
/// </remarks>
[CudaName("cudaGraphConditionalHandle")]
public sealed class cudaGraphConditionalHandle
{
    private readonly uint _defaultValue;
    private uint _value;

    /// <summary>Creates a conditional handle initialized to <c>0</c>.</summary>
    /// <remarks>
    /// <para>
    /// CUDA leaves a handle's start-of-execution value undefined when created without
    /// <c>cudaGraphCondAssignDefault</c>; this constructor initializes the handle deterministically to <c>0</c>.
    /// </para>
    /// <para>Result: deterministic default assignment.</para>
    /// <para>Source: CUDA Programming Guide 13.5, §4.2.4.1.</para>
    /// </remarks>
    public cudaGraphConditionalHandle()
        : this(0u)
    {
    }

    /// <summary>Creates a conditional handle initialized to <paramref name="defaultValue"/>.</summary>
    /// <param name="defaultValue">Value assigned on creation and before each launch of an owning <see cref="cudaGraphExec_t"/>.</param>
    /// <remarks>
    /// <para>
    /// CUDA leaves a handle's start-of-execution value undefined when created without
    /// <c>cudaGraphCondAssignDefault</c>; this constructor applies <paramref name="defaultValue"/> deterministically.
    /// </para>
    /// <para>Result: deterministic default assignment.</para>
    /// <para>Source: CUDA Programming Guide 13.5, §4.2.4.1.</para>
    /// </remarks>
    public cudaGraphConditionalHandle(uint defaultValue)
    {
        _defaultValue = defaultValue;
        _value = defaultValue;
    }

    /// <summary>Gets or sets the current condition value visible to host code.</summary>
    /// <remarks>
    /// <para>Result: exact latest value written by host or device code.</para>
    /// <para>Source: CUDA Programming Guide 13.5, §4.2.4.1.</para>
    /// </remarks>
    public uint Value
    {
        get => Volatile.Read(ref _value);
        set => Volatile.Write(ref _value, value);
    }

    internal void SetFromDevice(uint value) => Volatile.Write(ref _value, value);

    internal void ResetToDefault() => Volatile.Write(ref _value, _defaultValue);
}
