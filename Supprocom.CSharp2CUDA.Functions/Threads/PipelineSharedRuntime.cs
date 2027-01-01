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
    private readonly ClusterRuntime _launch;
    private readonly StageBarrier[] _produced;
    private readonly StageBarrier[] _consumed;
    private bool _unifiedInitialized;
    private int _producerCount;
    private int _consumerCount;
    private int _refCount;
    private long _committedCount;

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
        _launch.WaitUntil(
            CudaThread.Current,
            "cuda::pipeline::producer_acquire",
            () => _consumed[head % Stages].Phase >= head / Stages);

    internal void ProducerCommit(long head)
    {
        lock (_launch.Gate)
        {
            if (_produced[head % Stages].Arrive())
            {
                _committedCount++;
            }

            _launch.Progress();
        }
    }

    /// <summary>Waits until the stage at <paramref name="tail"/> and <paramref name="keepInFlight"/> more are committed.</summary>
    internal void WaitForConsumer(string call, long tail, int keepInFlight) =>
        _launch.WaitUntil(CudaThread.Current, call, () => CanConsume(tail, keepInFlight));

    internal bool TryWaitForConsumer(long tail, TimeSpan time) =>
        _launch.TryWait(CudaThread.Current, ClusterRuntime.ToMilliseconds(time), () => CanConsume(tail, keepInFlight: 0));

    internal void ConsumerRelease(long tail)
    {
        lock (_launch.Gate)
        {
            _ = _consumed[tail % Stages].Arrive();
            _launch.Progress();
        }
    }

    /// <summary>
    /// Decrements the reference count and destroys stage barriers on the last caller only.
    /// Does not invoke <c>arrive_and_drop()</c> on the stage barriers.
    /// </summary>
    internal bool Quit()
    {
        lock (_launch.Gate)
        {
            if (_refCount <= 0 || --_refCount > 0)
            {
                return false;
            }

            Array.Clear(_produced);
            Array.Clear(_consumed);
            return true;
        }
    }

    private bool CanConsume(long tail, int keepInFlight) =>
        _produced[tail % Stages].Phase > tail / Stages
        && (keepInFlight == 0 || _committedCount - tail > keepInFlight);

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

        /// <summary>Arrives once and returns whether that completed the phase.</summary>
        public bool Arrive()
        {
            Pending--;
            if (Pending != 0)
            {
                return false;
            }

            Phase++;
            Pending = Expected;
            return true;
        }
    }
}
