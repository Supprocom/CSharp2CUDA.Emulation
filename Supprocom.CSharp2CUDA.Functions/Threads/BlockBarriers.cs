using System.Collections.Concurrent;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>The <see cref="__mbarrier_t"/> objects in the shared memory of one thread block.</summary>
internal sealed class BlockBarriers(ClusterRuntime runtime)
{
    // PTX ISA mbarrier .layout::v0 has 20 bits for the expected and the pending arrival count.
    private const int CountBits = 20;

    public const uint MaximumExpectedCount = (1u << CountBits) - 1;

    private readonly ConcurrentDictionary<nint, BarrierState> _states = new();

    /// <summary>Gets the barriers of the block that the calling thread runs in.</summary>
    public static BlockBarriers Current => CudaThread.Current.Block.Barriers;

    public static uint PendingCount(__mbarrier_token_t token) => (uint)token._bits & MaximumExpectedCount;

    public void Clear() => _states.Clear();

    public void Init(ref __mbarrier_t bar, uint expectedCount, Action? completion)
    {
        var address = AddressOf(ref bar);
        if (expectedCount is 0 or > MaximumExpectedCount)
        {
            throw new InvalidOperationException(
                $"__mbarrier_init expected_count must be between 1 and {MaximumExpectedCount}, got {expectedCount}.");
        }

        lock (runtime.Gate)
        {
            runtime.ThrowIfStopped();
            Forget(address);
            _states[address] = new BarrierState(expectedCount, completion);
            bar._bits = 1;
        }
    }

    public void Invalidate(ref __mbarrier_t bar)
    {
        lock (runtime.Gate)
        {
            runtime.ThrowIfStopped();
            if (Find(ref bar).Completing)
            {
                throw new InvalidOperationException("__mbarrier_inval cannot run while phase completion executes.");
            }

            Forget(AddressOf(ref bar));
            bar._bits = 0;
        }
    }

    /// <summary>Returns the state of an initialized barrier, and throws for any other.</summary>
    public BarrierState Find(ref __mbarrier_t bar) =>
        _states.TryGetValue(AddressOf(ref bar), out var state) && bar._bits != 0
            ? state
            : throw new InvalidOperationException("The barrier object is not initialized or has been invalidated.");

    public __mbarrier_token_t Arrive(ref __mbarrier_t bar, long count, bool drop, long txCount, string call)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(txCount);
        return Change(ref bar, call, state =>
        {
            if (state.Expected == 0)
            {
                throw new InvalidOperationException($"{call}: barrier expected count is 0.");
            }

            if (count < 0 || count > state.Pending)
            {
                throw new InvalidOperationException(
                    $"{call}: arrive count {count} must be between 0 and pending count {state.Pending}.");
            }

            var token = new __mbarrier_token_t(state.Pending | (state.Phase << CountBits));
            state.OpenBytes = checked(state.OpenBytes + txCount);
            state.Pending -= (uint)count;
            state.Expected -= drop ? (uint)count : 0;
            return token;
        });
    }

    public void ExpectTx(ref __mbarrier_t bar, long txCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(txCount);
        _ = Change(ref bar, "barrier_expect_tx", state => state.OpenBytes = checked(state.OpenBytes + txCount));
    }

    public void CompleteTx(ref __mbarrier_t bar, long txBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(txBytes);
        _ = Change(ref bar, "the completion of a copy", state => state.OpenBytes = checked(state.OpenBytes - txBytes));
    }

    public bool TestWait(ref __mbarrier_t bar, __mbarrier_token_t token)
    {
        runtime.ThrowIfStopped();
        return IsPassed(Find(ref bar), token) || Missed("__mbarrier_test_wait");
    }

    public bool TestWaitParity(ref __mbarrier_t bar, bool phaseParity)
    {
        runtime.ThrowIfStopped();
        return HasParity(Find(ref bar), phaseParity) || Missed("__mbarrier_test_wait_parity");
    }

    public bool TryWait(ref __mbarrier_t bar, __mbarrier_token_t token, uint maxSleepNanosec)
    {
        var state = Find(ref bar);
        return IsPassed(state, token) || Sleep(state, maxSleepNanosec, () => state.Invalid || IsPassed(state, token));
    }

    public bool TryWaitParity(ref __mbarrier_t bar, bool phaseParity, uint maxSleepNanosec)
    {
        var state = Find(ref bar);
        return HasParity(state, phaseParity)
            || Sleep(state, maxSleepNanosec, () => state.Invalid || HasParity(state, phaseParity));
    }

    public void Wait(ref __mbarrier_t bar, __mbarrier_token_t token, string call)
    {
        var state = Find(ref bar);
        if (!IsPassed(state, token))
        {
            _ = runtime.Wait(CudaThread.Current, call, () => state.Invalid || IsPassed(state, token));
            ThrowIfInvalid(state);
        }
    }

    private static unsafe nint AddressOf(ref __mbarrier_t bar) =>
        CudaThread.Running is { } thread && thread.Block.Shared.Contains(in bar)
            ? (nint)Unsafe.AsPointer(ref bar)
            : throw new InvalidOperationException("The barrier object must reside in shared memory of a running launch.");

    private static bool IsPassed(BarrierState state, __mbarrier_token_t token)
    {
        var (phase, tokenPhase) = (state.Phase, token._bits >> CountBits);
        if (tokenPhase > phase)
        {
            throw new InvalidOperationException("The barrier token refers to a future phase.");
        }

        if (phase > tokenPhase + 1)
        {
            throw new InvalidOperationException(
                "The barrier token is older than the preceding phase and is no longer valid.");
        }

        return phase > tokenPhase;
    }

    private static bool HasParity(BarrierState state, bool phaseParity) =>
        phaseParity != ulong.IsOddInteger(state.Phase);

    private static void ThrowIfInvalid(BarrierState state)
    {
        if (state.Invalid)
        {
            throw new InvalidOperationException("The barrier object is not initialized or has been invalidated.");
        }
    }

    // A program that spins on a test has more threads than the machine has processors: the others need this one's.
    private static bool Yield()
    {
        _ = Thread.Yield();
        return false;
    }

    // A loop on a test may give up by itself after any number of tries, so the launch is never stopped for it.
    private bool Missed(string call)
    {
        runtime.CountMiss(CudaThread.Current, call, EndsBy.Outside);
        return Yield();
    }

    private bool Sleep(BarrierState state, uint maxSleepNanosec, Func<bool> ready)
    {
        var thread = CudaThread.Current;
        var milliseconds = (int)(maxSleepNanosec / TimeSpan.NanosecondsPerTick / TimeSpan.TicksPerMillisecond);
        if (milliseconds > 0 && runtime.Wait(thread, "__mbarrier_try_wait", ready, EndsBy.Miss, milliseconds))
        {
            ThrowIfInvalid(state);
            return true;
        }

        runtime.CountMiss(thread, "__mbarrier_try_wait", EndsBy.Launch);
        return Yield();
    }

    /// <summary>Changes the barrier, and completes the phase if nothing is missing any more.</summary>
    private TResult Change<TResult>(ref __mbarrier_t bar, string call, Func<BarrierState, TResult> change)
    {
        var state = Find(ref bar);
        TResult? result;
        while (!TryChange(state, change, out result))
        {
            _ = runtime.Wait(CudaThread.Current, call, () => !state.Completing);
        }

        return result;
    }

    /// <summary>Changes the barrier unless the completion function of its phase runs.</summary>
    private bool TryChange<TResult>(BarrierState state, Func<BarrierState, TResult> change, [MaybeNullWhen(false)] out TResult result)
    {
        Action? completion;
        lock (runtime.Gate)
        {
            runtime.ThrowIfStopped();
            ThrowIfInvalid(state);
            if (state.Completing)
            {
                result = default;
                return false;
            }

            result = change(state);
            runtime.CountProgress();
            completion = state.IsPhaseComplete ? state.Completion : null;
            state.Completing = completion is not null;
            if (completion is null)
            {
                if (state.IsPhaseComplete)
                {
                    CompletePhase(state);
                }

                return true;
            }
        }

        // The completion function runs outside the lock, because it may use the block's other calls.
        completion();
        lock (runtime.Gate)
        {
            CompletePhase(state);
        }

        return true;
    }

    private void CompletePhase(BarrierState state)
    {
        state.StartNextPhase();
        runtime.Progress();
    }

    private void Forget(nint address)
    {
        if (_states.TryRemove(address, out var state))
        {
            state.Invalid = true;
            runtime.Progress();
        }
    }
}
