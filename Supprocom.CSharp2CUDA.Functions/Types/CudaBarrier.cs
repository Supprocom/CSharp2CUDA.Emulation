using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>CUDA's <c>cuda::barrier</c>: an 8-byte, 8-aligned phased barrier backed by <see cref="__mbarrier_t"/>.</summary>
/// <remarks>
/// <para>
/// Optional completion delegates passed to <see cref="CudaCalls.init(ref CudaBarrier, long, Action)"/>
/// are stored in a per-block side table keyed by the shared-memory address of the barrier and cleared at block end,
/// keeping this struct 8 bytes and unmanaged.
/// </para>
/// <para>Result: exact phase, count, and completion semantics over <see cref="__mbarrier_t"/>.</para>
/// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier</c>; CUDA C++ Programming Guide, asynchronous barriers.</para>
/// </remarks>
[CudaName("cuda::barrier")]
[StructLayout(LayoutKind.Sequential, Size = 8)]
public struct CudaBarrier : IEquatable<CudaBarrier>
{
    internal __mbarrier_t _native;

    /// <summary>Returns the maximum arrival count supported by <c>cuda::barrier</c>.</summary>
    /// <remarks>
    /// <para>Result: exact (1048575, matching <c>__mbarrier_maximum_count()</c>).</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::max</c>; PTX ISA 9.5, <c>mbarrier</c> <c>.layout::v0</c>.</para>
    /// </remarks>
    [CudaName("max")]
    public static long max() => BlockSyncState.MaximumExpectedCount;

    /// <summary>Decrements the pending count of the current phase by 1 and returns its token.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if pending is already 0.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::arrive</c>.</para>
    /// </remarks>
    [CudaName("arrive")]
    public arrival_token arrive() => arrive(1);

    /// <summary>Decrements the pending count of the current phase by <paramref name="n"/> and returns its token.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> if <paramref name="n"/> is below 1 or above pending.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::arrive</c>.</para>
    /// </remarks>
    [CudaName("arrive")]
    public arrival_token arrive(long n)
    {
        if (n < 1)
        {
            throw new InvalidOperationException($"cuda::barrier::arrive count must be at least 1, got {n}.");
        }

        var token = BlockSyncState.For(CudaThread.Current.Block).Arrive(ref _native, n, drop: false, txCount: 0, "cuda::barrier");
        return new arrival_token(token);
    }

    /// <summary>Blocks until the phase represented by <paramref name="token"/> completes.</summary>
    /// <remarks>
    /// <para>Result: exact; throws <see cref="InvalidOperationException"/> on deadlock or invalid token.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::wait</c>.</para>
    /// </remarks>
    [CudaName("wait")]
    public void wait(arrival_token token) =>
        BlockSyncState.For(CudaThread.Current.Block).WaitToken(ref _native, token._token, "cuda::barrier");

    /// <summary>Arrives once on the barrier and waits for the current phase to complete.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::arrive_and_wait</c>.</para>
    /// </remarks>
    [CudaName("arrive_and_wait")]
    public void arrive_and_wait() => wait(arrive(1));

    /// <summary>Arrives once and decrements the expected count for subsequent phases.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::arrive_and_drop</c>.</para>
    /// </remarks>
    [CudaName("arrive_and_drop")]
    public void arrive_and_drop() =>
        _ = BlockSyncState.For(CudaThread.Current.Block).Arrive(ref _native, 1, drop: true, txCount: 0, "cuda::barrier");

    /// <summary>Compares two barrier values for bitwise equality.</summary>
    public static bool operator ==(CudaBarrier left, CudaBarrier right) => left._native == right._native;

    /// <summary>Compares two barrier values for bitwise inequality.</summary>
    public static bool operator !=(CudaBarrier left, CudaBarrier right) => left._native != right._native;

    /// <summary>Compares this barrier value with another for bitwise equality.</summary>
    public bool Equals(CudaBarrier other) => _native == other._native;

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is CudaBarrier other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => _native.GetHashCode();

    /// <summary>Opaque token returned by <see cref="arrive()"/> and <see cref="CudaCalls.barrier_arrive_tx"/>.</summary>
    /// <remarks>
    /// <para>Result: exact size (8 bytes) matching <see cref="__mbarrier_token_t"/>.</para>
    /// <para>Source: libcu++ / CUDA C++ Standard Library, <c>cuda::barrier::arrival_token</c>.</para>
    /// </remarks>
    [CudaName("arrival_token")]
    [StructLayout(LayoutKind.Sequential, Size = 8)]
    public readonly struct arrival_token : IEquatable<arrival_token>
    {
        internal readonly __mbarrier_token_t _token;

        internal arrival_token(__mbarrier_token_t token)
        {
            _token = token;
        }

        /// <summary>Compares two arrival tokens for bitwise equality.</summary>
        public static bool operator ==(arrival_token left, arrival_token right) => left._token == right._token;

        /// <summary>Compares two arrival tokens for bitwise inequality.</summary>
        public static bool operator !=(arrival_token left, arrival_token right) => left._token != right._token;

        /// <summary>Compares this arrival token with another for bitwise equality.</summary>
        public bool Equals(arrival_token other) => _token == other._token;

        /// <inheritdoc/>
        public override bool Equals(object? obj) => obj is arrival_token other && Equals(other);

        /// <inheritdoc/>
        public override int GetHashCode() => _token.GetHashCode();
    }
}
