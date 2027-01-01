using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Coordinates per-block state for mbarrier objects, <c>cuda::barrier</c> completion delegates,
/// pipeline shared states, semaphores, and deadlock detection without modifying <see cref="ThreadBlock"/>.
/// </summary>
internal sealed class BlockSyncState
{
    internal const uint MaximumExpectedCount = 1048575u;

    private const ulong CountMask = 0xFFFFFu;

    // UGG override: UGG7001
    // Why: PTX ISA mbarrier .layout::v0 reserves bits 0..19 for expected/pending arrival counts and tracks one prior phase (lag 1).
    private const int PendingShift = 20;
    private const int PhaseShift = 40;
    private const ulong InitializedBit = 1UL << 63;

    // UGG override: UGG7001
    // Why: PTX ISA mbarrier tracks parity of the immediately preceding phase (offset 1).
    private const ulong CompletedPhaseLag = 1UL;
    private const long NanosecondsPerMillisecond = TimeSpan.TicksPerMillisecond * TimeSpan.NanosecondsPerTick;
    private const int DeadlockTryWaitLimit = 1000;
    // UGG override: UGG7001
    // Why: bounded polling wait lets blocked threads wake periodically to observe ThreadBlock.ThrowIfStopped() while PulseAll wakes them immediately on progress.
    private const int WaitPollMilliseconds = 25;

    private static readonly ConditionalWeakTable<ThreadBlock, BlockSyncState> States = new();

    private readonly object _gate = new();
    private readonly Dictionary<nint, BarrierExtra> _barriers = [];
    private readonly Dictionary<int, PipelineSharedRuntime> _pipelines = [];
    private readonly Dictionary<int, WaitEntry> _waitingThreads = [];
    private readonly Dictionary<int, TryWaitStreak> _tryWaitStreaks = [];
    private readonly Dictionary<int, (nint Address, ulong Phase)> _tryWaitSeen = [];
    private readonly HashSet<int> _stuckTryWaitThreads = [];
    private readonly Dictionary<int, long> _pipelineCommitSeq = [];

    private int _waveId = -1;
    private long _progressVersion;
    private int _nextPipelineId;
    private Exception? _deadlock;

    internal static BlockSyncState For(ThreadBlock block)
    {
        var state = States.GetValue(block, static _ => new BlockSyncState());
        var waveId = block.Runtime.WaveId;
        if (Volatile.Read(ref state._waveId) != waveId)
        {
            state.ResetIfWaveChanged(waveId);
        }

        return state;
    }

    internal static uint GetTokenPendingCount(__mbarrier_token_t token) =>
        (uint)(token._bits & CountMask);

    internal void RecordProgress()
    {
        lock (_gate)
        {
            SignalProgressLocked();
        }
    }

    internal void InitBarrier(ref __mbarrier_t bar, uint expectedCount, Action? completion)
    {
        var address = RequireSharedAddress(ref bar);
        if (expectedCount == 0 || expectedCount > MaximumExpectedCount)
        {
            throw new InvalidOperationException(
                $"__mbarrier_init expected_count must be between 1 and {MaximumExpectedCount}, got {expectedCount}.");
        }

        lock (_gate)
        {
            ThrowIfFailed();
            bar._bits = PackBarrierBits(expectedCount, expectedCount, 0);
            _barriers[address] = new BarrierExtra
            {
                Phase = 0,
                Completion = completion,
            };
            SignalProgressLocked();
        }

        Interlocked.MemoryBarrier();
    }

    internal void InvalidateBarrier(ref __mbarrier_t bar)
    {
        var address = RequireSharedAddress(ref bar);
        lock (_gate)
        {
            ThrowIfFailed();
            var extra = RequireInitializedLocked(ref bar, address);
            if (extra.Completing)
            {
                throw new InvalidOperationException("__mbarrier_inval cannot run while phase completion executes.");
            }

            bar._bits = 0;
            _barriers.Remove(address);
            SignalProgressLocked();
        }

        Interlocked.MemoryBarrier();
    }

    internal void ValidateBarrierInitialized(ref __mbarrier_t bar)
    {
        var address = RequireSharedAddress(ref bar);
        lock (_gate)
        {
            ThrowIfFailed();
            _ = RequireInitializedLocked(ref bar, address);
        }
    }

    internal __mbarrier_token_t Arrive(ref __mbarrier_t bar, long arriveCount, bool drop, long txCount, string callName)
    {
        if (txCount < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(txCount), txCount, "Transaction byte count cannot be negative.");
        }

        var address = RequireSharedAddress(ref bar);
        Interlocked.MemoryBarrier();

        Action? completionToRun = null;
        __mbarrier_token_t token;
        BarrierExtra extra;
        var completedNow = false;

        lock (_gate)
        {
            extra = WaitForCompletionIdleLocked(ref bar, address);
            token = ApplyArriveLocked(ref bar, extra, arriveCount, drop, txCount, callName, out completedNow, out completionToRun);
        }

        if (completedNow)
        {
            FinishPhase(ref bar, extra, completionToRun);
        }

        return token;
    }

    internal void ExpectTx(ref __mbarrier_t bar, long txCount)
    {
        if (txCount < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(txCount), txCount, "Transaction byte count cannot be negative.");
        }

        var address = RequireSharedAddress(ref bar);
        Action? completionToRun = null;
        BarrierExtra extra;
        var completedNow = false;

        lock (_gate)
        {
            extra = WaitForCompletionIdleLocked(ref bar, address);
            extra.TxExpected = checked(extra.TxExpected + txCount);
            completedNow = CheckPhaseCompleteLocked(ref bar, extra, out completionToRun);
            RecordStreakResetLocked();
        }

        if (completedNow)
        {
            FinishPhase(ref bar, extra, completionToRun);
        }
    }

    internal void CompleteTx(ref __mbarrier_t bar, long txBytes)
    {
        if (txBytes < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(txBytes), txBytes, "Completed transaction byte count cannot be negative.");
        }

        var address = RequireSharedAddress(ref bar);
        Interlocked.MemoryBarrier();

        Action? completionToRun = null;
        BarrierExtra extra;
        var completedNow = false;

        lock (_gate)
        {
            extra = WaitForCompletionIdleLocked(ref bar, address);
            extra.TxCompleted = checked(extra.TxCompleted + txBytes);
            completedNow = CheckPhaseCompleteLocked(ref bar, extra, out completionToRun);
            RecordStreakResetLocked();
        }

        if (completedNow)
        {
            FinishPhase(ref bar, extra, completionToRun);
        }
    }

    internal bool TestWait(ref __mbarrier_t bar, __mbarrier_token_t token)
    {
        var address = RequireSharedAddress(ref bar);
        bool done;
        lock (_gate)
        {
            ThrowIfFailed();
            var extra = RequireInitializedLocked(ref bar, address);
            var tokenPhase = token._bits >> PendingShift;
            done = IsTokenPhaseComplete(extra.Phase, tokenPhase);
        }

        if (done)
        {
            Interlocked.MemoryBarrier();
        }

        return done;
    }

    internal bool TestWaitParity(ref __mbarrier_t bar, bool phaseParity)
    {
        var address = RequireSharedAddress(ref bar);
        bool done;
        lock (_gate)
        {
            ThrowIfFailed();
            var extra = RequireInitializedLocked(ref bar, address);
            var currentParity = (extra.Phase & 1UL) != 0;
            done = phaseParity != currentParity;
        }

        if (done)
        {
            Interlocked.MemoryBarrier();
        }

        return done;
    }

    internal bool TryWait(ref __mbarrier_t bar, __mbarrier_token_t token, uint maxSleepNanosec)
    {
        var address = RequireSharedAddress(ref bar);
        var tokenPhase = token._bits >> PendingShift;
        return TryWaitCore(ref bar, address, maxSleepNanosec, byParity: false, tokenPhase, phaseParity: false);
    }

    internal bool TryWaitParity(ref __mbarrier_t bar, bool phaseParity, uint maxSleepNanosec)
    {
        var address = RequireSharedAddress(ref bar);
        return TryWaitCore(ref bar, address, maxSleepNanosec, byParity: true, tokenPhase: 0, phaseParity);
    }

    internal void WaitToken(ref __mbarrier_t bar, __mbarrier_token_t token, string callName)
    {
        var address = RequireSharedAddress(ref bar);
        var tokenPhase = token._bits >> PendingShift;
        var thread = CudaThread.Current;
        var threadId = ThreadIndex(thread);

        lock (_gate)
        {
            ThrowIfFailed();
            try
            {
                while (true)
                {
                    ThrowIfFailed();
                    thread.Block.ThrowIfStopped();
                    var extra = RequireInitializedLocked(ref bar, address);
                    if (IsTokenPhaseComplete(extra.Phase, tokenPhase))
                    {
                        break;
                    }

                    _waitingThreads[threadId] = new WaitEntry(
                        callName,
                        () => _barriers.TryGetValue(address, out var cur) && cur.Phase != tokenPhase);
                    CheckDeadlockLocked(thread.Block);
                    _ = Monitor.Wait(_gate, WaitPollMilliseconds);
                }
            }
            finally
            {
                _ = _waitingThreads.Remove(threadId);
            }
        }

        Interlocked.MemoryBarrier();
    }

    internal void IncrementPipelineCommit(int threadId)
    {
        lock (_gate)
        {
            _ = _pipelineCommitSeq.TryGetValue(threadId, out var current);
            _pipelineCommitSeq[threadId] = current + 1;
        }
    }

    internal long GetPipelineCommitCount(int threadId)
    {
        lock (_gate)
        {
            return _pipelineCommitSeq.GetValueOrDefault(threadId);
        }
    }

    internal int CreatePipelineRuntime(int stages)
    {
        lock (_gate)
        {
            var id = ++_nextPipelineId;
            _pipelines[id] = new PipelineSharedRuntime(stages);
            return id;
        }
    }

    internal PipelineSharedRuntime GetPipelineRuntime(int runtimeId)
    {
        lock (_gate)
        {
            return _pipelines.TryGetValue(runtimeId, out var runtime)
                ? runtime
                : throw new InvalidOperationException("CudaPipelineSharedState is not valid for the current block.");
        }
    }

    internal void WaitCondition(string reason, Func<bool> isSatisfied)
    {
        var thread = CudaThread.Current;
        var threadId = ThreadIndex(thread);

        lock (_gate)
        {
            ThrowIfFailed();
            try
            {
                while (true)
                {
                    ThrowIfFailed();
                    thread.Block.ThrowIfStopped();
                    if (isSatisfied())
                    {
                        break;
                    }

                    _waitingThreads[threadId] = new WaitEntry(reason, isSatisfied);
                    CheckDeadlockLocked(thread.Block);
                    _ = Monitor.Wait(_gate, WaitPollMilliseconds);
                }
            }
            finally
            {
                _ = _waitingThreads.Remove(threadId);
            }
        }

        Interlocked.MemoryBarrier();
    }

    internal void ExecuteUnderGate(Action action)
    {
        lock (_gate)
        {
            action();
        }
    }

    internal T ExecuteUnderGate<T>(Func<T> action)
    {
        lock (_gate)
        {
            return action();
        }
    }

    internal void RegisterExternalWait(CudaThread thread, string reason)
    {
        lock (_gate)
        {
            ThrowIfFailed();
            _waitingThreads[ThreadIndex(thread)] = new WaitEntry(reason, static () => false);
            CheckDeadlockLocked(thread.Block);
        }
    }

    internal void UnregisterExternalWait(CudaThread thread)
    {
        lock (_gate)
        {
            _ = _waitingThreads.Remove(ThreadIndex(thread));
        }
    }

    internal void CheckExternalDeadlock(CudaThread thread)
    {
        lock (_gate)
        {
            ThrowIfFailed();
            CheckDeadlockLocked(thread.Block);
        }
    }

    private static nint RequireSharedAddress(ref __mbarrier_t bar)
    {
        var thread = CudaThread.Running;
        if (thread is null || !thread.Block.Shared.Contains(in bar))
        {
            throw new InvalidOperationException("The barrier object must reside in shared memory of a running launch.");
        }

        unsafe
        {
            return (nint)Unsafe.AsPointer(ref bar);
        }
    }

    private static int ThreadIndex(CudaThread thread) =>
        (thread.Warp * ThreadBlock.WarpSize) + thread.Lane;

    private static ulong PackBarrierBits(uint expected, uint pending, ulong phase) =>
        InitializedBit | (expected & CountMask) | ((pending & CountMask) << PendingShift) | ((phase & CountMask) << PhaseShift);

    private static (uint Expected, uint Pending) UnpackCounts(ulong bits) =>
        ((uint)(bits & CountMask), (uint)((bits >> PendingShift) & CountMask));

    private static __mbarrier_token_t MakeToken(ulong phase, uint pendingBefore) =>
        new((pendingBefore & CountMask) | (phase << PendingShift));

    private static bool IsTokenPhaseComplete(ulong currentPhase, ulong tokenPhase)
    {
        if (tokenPhase > currentPhase)
        {
            throw new InvalidOperationException("The barrier token refers to a future phase.");
        }

        var diff = currentPhase - tokenPhase;
        if (diff > CompletedPhaseLag)
        {
            throw new InvalidOperationException(
                "The barrier token is older than the preceding phase and is no longer valid.");
        }

        return diff == CompletedPhaseLag;
    }

    private void ResetIfWaveChanged(int waveId)
    {
        lock (_gate)
        {
            if (_waveId != waveId)
            {
                _barriers.Clear();
                _pipelines.Clear();
                _waitingThreads.Clear();
                _tryWaitStreaks.Clear();
                _tryWaitSeen.Clear();
                _stuckTryWaitThreads.Clear();
                _pipelineCommitSeq.Clear();
                _deadlock = null;
                _progressVersion = 0;
                Volatile.Write(ref _waveId, waveId);
            }
        }
    }

    private void ThrowIfFailed()
    {
        if (_deadlock is { } error)
        {
            throw error;
        }
    }

    private void RecordStreakResetLocked()
    {
        _progressVersion++;
        _tryWaitStreaks.Clear();
        _stuckTryWaitThreads.Clear();
    }

    private void SignalProgressLocked()
    {
        RecordStreakResetLocked();
        _tryWaitSeen.Clear();
        Monitor.PulseAll(_gate);
    }

    private BarrierExtra RequireInitializedLocked(ref __mbarrier_t bar, nint address)
    {
        if ((bar._bits & InitializedBit) == 0 || !_barriers.TryGetValue(address, out var extra))
        {
            throw new InvalidOperationException("The barrier object is not initialized or has been invalidated.");
        }

        return extra;
    }

    private BarrierExtra WaitForCompletionIdleLocked(ref __mbarrier_t bar, nint address)
    {
        while (true)
        {
            ThrowIfFailed();
            var thread = CudaThread.Current;
            thread.Block.ThrowIfStopped();
            var extra = RequireInitializedLocked(ref bar, address);
            if (!extra.Completing)
            {
                return extra;
            }

            _ = Monitor.Wait(_gate, WaitPollMilliseconds);
        }
    }

    private __mbarrier_token_t ApplyArriveLocked(
        ref __mbarrier_t bar,
        BarrierExtra extra,
        long arriveCount,
        bool drop,
        long txCount,
        string callName,
        out bool completedNow,
        out Action? completionToRun)
    {
        var (expected, pending) = UnpackCounts(bar._bits);
        if (expected == 0)
        {
            throw new InvalidOperationException($"{callName}: barrier expected count is 0.");
        }

        if (arriveCount < 0 || arriveCount > pending)
        {
            throw new InvalidOperationException(
                $"{callName}: arrive count {arriveCount} must be between 0 and pending count {pending}.");
        }

        if (drop && arriveCount > expected)
        {
            throw new InvalidOperationException(
                $"{callName}: drop count {arriveCount} exceeds expected count {expected}.");
        }

        var token = MakeToken(extra.Phase, pending);
        pending -= (uint)arriveCount;
        if (drop)
        {
            expected -= (uint)arriveCount;
        }

        extra.TxExpected = checked(extra.TxExpected + txCount);
        bar._bits = PackBarrierBits(expected, pending, extra.Phase);
        completedNow = CheckPhaseCompleteLocked(ref bar, extra, out completionToRun);
        RecordStreakResetLocked();
        return token;
    }

    private static bool CheckPhaseCompleteLocked(ref __mbarrier_t bar, BarrierExtra extra, out Action? completionToRun)
    {
        var (_, pending) = UnpackCounts(bar._bits);
        if (pending == 0 && extra.TxExpected == extra.TxCompleted)
        {
            extra.Completing = true;
            completionToRun = extra.Completion;
            return true;
        }

        completionToRun = null;
        return false;
    }

    private void FinishPhase(ref __mbarrier_t bar, BarrierExtra extra, Action? completionToRun)
    {
        try
        {
            completionToRun?.Invoke();
        }
        finally
        {
            lock (_gate)
            {
                var (expected, _) = UnpackCounts(bar._bits);
                extra.Phase++;
                extra.TxExpected = 0;
                extra.TxCompleted = 0;
                extra.Completing = false;
                bar._bits = PackBarrierBits(expected, expected, extra.Phase);
                SignalProgressLocked();
            }

            Interlocked.MemoryBarrier();
        }
    }

    private bool TryWaitCore(
        ref __mbarrier_t bar,
        nint address,
        uint maxSleepNanosec,
        bool byParity,
        ulong tokenPhase,
        bool phaseParity)
    {
        var thread = CudaThread.Current;
        var threadId = ThreadIndex(thread);
        var done = maxSleepNanosec == 0
            ? TryWaitImmediate(ref bar, address, thread, threadId, byParity, tokenPhase, phaseParity)
            : TryWaitTimed(ref bar, address, thread, threadId, maxSleepNanosec, byParity, tokenPhase, phaseParity);

        if (done)
        {
            Interlocked.MemoryBarrier();
        }

        return done;
    }

    private bool TryWaitImmediate(
        ref __mbarrier_t bar,
        nint address,
        CudaThread thread,
        int threadId,
        bool byParity,
        ulong tokenPhase,
        bool phaseParity)
    {
        lock (_gate)
        {
            ThrowIfFailed();
            thread.Block.ThrowIfStopped();
            var extra = RequireInitializedLocked(ref bar, address);
            if (IsWaitComplete(extra, byParity, tokenPhase, phaseParity))
            {
                return true;
            }

            var key = (address, extra.Phase);
            var repeated = _tryWaitSeen.TryGetValue(threadId, out var seen) && seen == key;
            _tryWaitSeen[threadId] = key;
            RecordTryWaitMissLocked(thread.Block, threadId);
            if (repeated && _waitingThreads.Count + _tryWaitStreaks.Count < CountLiveThreads(thread.Block))
            {
                _ = Monitor.Wait(_gate, WaitPollMilliseconds);
                ThrowIfFailed();
                thread.Block.ThrowIfStopped();
                extra = RequireInitializedLocked(ref bar, address);
                return IsWaitComplete(extra, byParity, tokenPhase, phaseParity);
            }

            return false;
        }
    }

    private bool TryWaitTimed(
        ref __mbarrier_t bar,
        nint address,
        CudaThread thread,
        int threadId,
        uint maxSleepNanosec,
        bool byParity,
        ulong tokenPhase,
        bool phaseParity)
    {
        var start = Stopwatch.GetTimestamp();
        lock (_gate)
        {
            while (true)
            {
                ThrowIfFailed();
                thread.Block.ThrowIfStopped();
                var extra = RequireInitializedLocked(ref bar, address);
                if (IsWaitComplete(extra, byParity, tokenPhase, phaseParity))
                {
                    return true;
                }

                var elapsedNs = ElapsedNanoseconds(start);
                if (elapsedNs >= maxSleepNanosec)
                {
                    break;
                }

                var remainingNs = maxSleepNanosec - elapsedNs;
                if (remainingNs < NanosecondsPerMillisecond)
                {
                    _ = Monitor.Wait(_gate, 0);
                    break;
                }

                _ = Monitor.Wait(
                    _gate,
                    remainingNs >= WaitPollMilliseconds * NanosecondsPerMillisecond
                        ? WaitPollMilliseconds
                        : (int)(remainingNs / NanosecondsPerMillisecond));
            }

            RecordTryWaitMissLocked(thread.Block, threadId);
            return false;
        }
    }

    private static bool IsWaitComplete(BarrierExtra extra, bool byParity, ulong tokenPhase, bool phaseParity) =>
        byParity
            ? phaseParity != ((extra.Phase & 1UL) != 0)
            : IsTokenPhaseComplete(extra.Phase, tokenPhase);

    private static long ElapsedNanoseconds(long startTimestamp)
    {
        var elapsedTicks = Stopwatch.GetTimestamp() - startTimestamp;
        return (long)((Int128)elapsedTicks * 1_000_000_000L / Stopwatch.Frequency);
    }

    private void RecordTryWaitMissLocked(ThreadBlock block, int threadId)
    {
        if (_tryWaitStreaks.TryGetValue(threadId, out var streak) && streak.Version == _progressVersion)
        {
            var nextCount = streak.Count + 1;
            _tryWaitStreaks[threadId] = new TryWaitStreak(_progressVersion, nextCount);
            if (nextCount >= DeadlockTryWaitLimit)
            {
                _ = _stuckTryWaitThreads.Add(threadId);
                var liveCount = CountLiveThreads(block);
                if (liveCount > 0 && _waitingThreads.Count + _stuckTryWaitThreads.Count >= liveCount)
                {
                    var stuckCount = _waitingThreads.Count;
                    foreach (var id in _stuckTryWaitThreads)
                    {
                        if (!_waitingThreads.ContainsKey(id))
                        {
                            stuckCount++;
                        }
                    }

                    if (stuckCount == liveCount)
                    {
                        StopDeadlockLocked(block, "__mbarrier_try_wait made no progress across all unfinished threads");
                    }
                }
            }

            return;
        }

        _tryWaitStreaks[threadId] = new TryWaitStreak(_progressVersion, 1);
    }

    private void CheckDeadlockLocked(ThreadBlock block)
    {
        var liveCount = CountLiveThreads(block);
        if (liveCount > 0 && _waitingThreads.Count == liveCount && !_waitingThreads.Values.Any(static entry => entry.IsReady()))
        {
            var reasons = string.Join("; ", _waitingThreads.Values.Select(entry => entry.Reason).Distinct(StringComparer.Ordinal));
            StopDeadlockLocked(block, reasons);
        }
    }

    private void StopDeadlockLocked(ThreadBlock block, string detail)
    {
        if (_deadlock is null)
        {
            _deadlock = new InvalidOperationException(
                $"Deadlock in block ({block.BlockIdx.x}, {block.BlockIdx.y}, {block.BlockIdx.z}): " +
                $"every unfinished thread is waiting and no call can complete: {detail}.");
            Monitor.PulseAll(_gate);
        }

        throw _deadlock;
    }

    private static int CountLiveThreads(ThreadBlock block)
    {
        var dim = block.BlockDim;
        var total = checked((int)((ulong)dim.x * dim.y * dim.z));
        var warps = (total + ThreadBlock.WarpSize - 1) / ThreadBlock.WarpSize;
        var live = 0;
        for (var w = 0; w < warps; w++)
        {
            live += BitOperations.PopCount(block.LiveLanes(w));
        }

        return live;
    }

    private sealed class BarrierExtra
    {
        public ulong Phase { get; set; }

        public long TxExpected { get; set; }

        public long TxCompleted { get; set; }

        public bool Completing { get; set; }

        public Action? Completion { get; set; }
    }

    private readonly record struct WaitEntry(string Reason, Func<bool> IsReady);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct TryWaitStreak(long Version, int Count);
}
