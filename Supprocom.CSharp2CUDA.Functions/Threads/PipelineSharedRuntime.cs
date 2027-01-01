using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>What the threads of a block share behind a <see cref="CudaPipelineSharedState"/>.</summary>
internal sealed class PipelineSharedRuntime
{
    private readonly ClusterRuntime _launch;
    private readonly StageBarrier[] _produced;
    private readonly StageBarrier[] _consumed;
    private bool _unifiedInitialized;
    private int _producerCount;
    private int _consumerCount;
    private int _refCount;

    private PipelineSharedRuntime(ClusterRuntime launch, int stages)
    {
        _launch = launch;
        _produced = new StageBarrier[stages];
        _consumed = new StageBarrier[stages];
    }

    private int Stages => _produced.Length;

    /// <summary>Creates a pipeline in the calling thread's block and returns its number.</summary>
    internal static int Create(int stages)
    {
        var block = CudaThread.Current.Block;
        lock (block.Runtime.Gate)
        {
            block.Pipelines.Add(new PipelineSharedRuntime(block.Runtime, stages));
            return block.Pipelines.Count;
        }
    }

    /// <summary>Returns the pipeline with this number in the calling thread's block.</summary>
    internal static PipelineSharedRuntime Get(int number)
    {
        var block = CudaThread.Current.Block;
        lock (block.Runtime.Gate)
        {
            return number > 0 && number <= block.Pipelines.Count
                ? block.Pipelines[number - 1]
                : throw new InvalidOperationException("CudaPipelineSharedState is not valid for the current block.");
        }
    }

    internal void RegisterUnified(int groupSize)
    {
        lock (_launch.Gate)
        {
            if (!_unifiedInitialized)
            {
                _unifiedInitialized = true;
                (_producerCount, _consumerCount, _refCount) = (groupSize, groupSize, groupSize);
                InitBarriers();
            }
        }
    }

    internal void RegisterPartitioned(pipeline_role role)
    {
        lock (_launch.Gate)
        {
            _producerCount += role == pipeline_role.producer ? 1 : 0;
            _consumerCount += role == pipeline_role.producer ? 0 : 1;
            _refCount++;
            InitBarriers();
        }
    }

    /// <summary>Waits until the stage at <paramref name="head"/> is free. The first round of stages is.</summary>
    internal void WaitForProducer(long head) =>
        _ = _launch.Wait(
            CudaThread.Current,
            "cuda::pipeline::producer_acquire",
            () => _consumed[head % Stages].Phase >= head / Stages);

    internal void ProducerCommit(long head)
    {
        lock (_launch.Gate)
        {
            _produced[head % Stages].Arrive();
            _launch.Progress();
        }
    }

    /// <summary>Waits until the stage at <paramref name="tail"/> is committed.</summary>
    internal void WaitForConsumer(long tail) =>
        _ = _launch.Wait(CudaThread.Current, "cuda::pipeline::consumer_wait", () => CanConsume(tail));

    internal bool TryWaitForConsumer(long tail, TimeSpan time)
    {
        const string call = "cuda::pipeline::consumer_wait_for";
        var thread = CudaThread.Current;
        var milliseconds = ClusterRuntime.ToMilliseconds(time);
        var endsBy = milliseconds == Timeout.Infinite ? EndsBy.Outside : EndsBy.Miss;
        if (_launch.Wait(thread, call, () => CanConsume(tail), endsBy, milliseconds))
        {
            return true;
        }

        // A loop on this call may give up by itself after any number of tries.
        _launch.CountMiss(thread, call, EndsBy.Outside);
        return false;
    }

    internal void ConsumerRelease(long tail)
    {
        lock (_launch.Gate)
        {
            _consumed[tail % Stages].Arrive();
            _launch.Progress();
        }
    }

    /// <summary>
    /// Drops the caller from the stage barriers of its sides, as <c>arrive_and_drop()</c> does, so that nobody waits
    /// for it. Then decrements the reference count and destroys stage barriers on the last caller only.
    /// </summary>
    /// <param name="role">The side of a partitioned caller.</param>
    /// <param name="isUnified">Whether the caller is on both sides.</param>
    /// <param name="head">How often the caller has committed.</param>
    /// <param name="tail">How often the caller has released.</param>
    internal bool Quit(pipeline_role role, bool isUnified, long head, long tail)
    {
        lock (_launch.Gate)
        {
            if (isUnified || role == pipeline_role.producer)
            {
                for (var stage = 0; stage < Stages; stage++)
                {
                    _produced[stage].Drop(Arrivals(head, stage), completesAlone: false);
                }
            }

            if (isUnified || role == pipeline_role.consumer)
            {
                for (var stage = 0; stage < Stages; stage++)
                {
                    _consumed[stage].Drop(Arrivals(tail, stage), completesAlone: true);
                }
            }

            _launch.Progress();
            if (_refCount <= 0 || --_refCount > 0)
            {
                return false;
            }

            Array.Clear(_produced);
            Array.Clear(_consumed);
            return true;
        }
    }

    private bool CanConsume(long tail) => _produced[tail % Stages].Phase > tail / Stages;

    // How many of a thread's first count commits or releases were at this stage.
    private long Arrivals(long count, int stage) => (count / Stages) + (stage < count % Stages ? 1 : 0);

    private void InitBarriers()
    {
        Array.Fill(_produced, new StageBarrier { Expected = _producerCount, Pending = _producerCount });
        Array.Fill(_consumed, new StageBarrier { Expected = _consumerCount, Pending = _consumerCount });
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StageBarrier
    {
        public int Expected;
        public int Pending;
        public long Phase;

        /// <summary>Arrives once; the last arrival completes the phase.</summary>
        public void Arrive()
        {
            Pending--;
            if (Pending == 0)
            {
                Complete();
            }
        }

        /// <summary>Leaves the barrier after <paramref name="arrivals"/> arrivals, which can complete the phase.</summary>
        /// <param name="arrivals">How often the caller has arrived here.</param>
        /// <param name="completesAlone">
        /// Whether the last one to leave completes a phase that nobody has arrived at. It frees a stage for the
        /// producers, but a stage that nobody wrote has nothing to read.
        /// </param>
        public void Drop(long arrivals, bool completesAlone)
        {
            var hasArrived = arrivals > Phase;
            var someoneArrived = Pending < Expected;
            Expected--;
            if (hasArrived)
            {
                return;
            }

            Pending--;
            if (Pending == 0 && (someoneArrived || completesAlone))
            {
                Complete();
            }
        }

        private void Complete()
        {
            Phase++;
            Pending = Expected;
        }
    }
}
