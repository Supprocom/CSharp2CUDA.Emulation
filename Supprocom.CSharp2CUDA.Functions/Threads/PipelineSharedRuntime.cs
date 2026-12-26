using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Per-block runtime state backing <see cref="CudaPipelineSharedState"/>.
/// Uses initial parities consumed = true and produced = false so the first <see cref="Stages"/>
/// producer acquires proceed without blocking. <see cref="Quit"/> decrements the reference count
/// and destroys stage barriers only on the last caller returning <see langword="true"/> without
/// calling <c>arrive_and_drop()</c> on stage barriers.
/// </summary>
internal sealed class PipelineSharedRuntime
{
    private readonly StageBarrier[] _produced;
    private readonly StageBarrier[] _consumed;
    private bool _unifiedInitialized;

    internal PipelineSharedRuntime(int stages)
    {
        Stages = stages;
        _produced = new StageBarrier[stages];
        _consumed = new StageBarrier[stages];
    }

    internal int Stages { get; }

    internal int ProducerCount { get; private set; }

    internal int ConsumerCount { get; private set; }

    internal int RefCount { get; private set; }

    internal long CommittedCount { get; private set; }

    internal bool Destroyed { get; private set; }

    internal void RegisterUnified(int groupSize)
    {
        if (_unifiedInitialized)
        {
            return;
        }

        _unifiedInitialized = true;
        ProducerCount = groupSize;
        ConsumerCount = groupSize;
        RefCount = groupSize;
        InitBarriers(groupSize, groupSize);
    }

    internal void RegisterPartitioned(pipeline_role role)
    {
        if (role == pipeline_role.producer)
        {
            ProducerCount++;
        }
        else
        {
            ConsumerCount++;
        }

        RefCount++;
        InitBarriers(ProducerCount, ConsumerCount);
    }

    internal bool CanProducerAcquire(long head)
    {
        var cycle = head / Stages;
        if (cycle == 0)
        {
            // Initial consumed parity is true, allowing the first Stages acquires without blocking.
            return true;
        }

        var stage = (int)(head % Stages);
        return _consumed[stage].Phase >= (ulong)cycle;
    }

    internal void ProducerCommit(long head)
    {
        var stage = (int)(head % Stages);
        ref var barrier = ref _produced[stage];
        barrier.Pending--;
        if (barrier.Pending == 0)
        {
            barrier.Phase++;
            barrier.Pending = barrier.Expected;
            CommittedCount++;
        }
    }

    internal bool CanConsumerWait(long tail)
    {
        var cycle = tail / Stages;
        var stage = (int)(tail % Stages);
        return _produced[stage].Phase > (ulong)cycle;
    }

    internal bool CanConsumerWaitPrior(long tail, int keepInFlight) =>
        keepInFlight == 0
            ? CanConsumerWait(tail)
            : CommittedCount - tail > keepInFlight && CanConsumerWait(tail);

    internal void ConsumerRelease(long tail)
    {
        var stage = (int)(tail % Stages);
        ref var barrier = ref _consumed[stage];
        barrier.Pending--;
        if (barrier.Pending == 0)
        {
            barrier.Phase++;
            barrier.Pending = barrier.Expected;
        }
    }

    /// <summary>
    /// Decrements the reference count and destroys stage barriers on the last caller only.
    /// Does not invoke <c>arrive_and_drop()</c> on the stage barriers.
    /// </summary>
    internal bool Quit()
    {
        if (RefCount <= 0)
        {
            return false;
        }

        RefCount--;
        if (RefCount == 0)
        {
            Destroyed = true;
            Array.Clear(_produced);
            Array.Clear(_consumed);
            return true;
        }

        return false;
    }

    private void InitBarriers(int producerExpected, int consumerExpected)
    {
        for (var i = 0; i < Stages; i++)
        {
            _produced[i].Expected = producerExpected;
            _produced[i].Pending = producerExpected;
            _consumed[i].Expected = consumerExpected;
            _consumed[i].Pending = consumerExpected;
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StageBarrier
    {
        public int Expected;
        public int Pending;
        public ulong Phase;
    }
}
