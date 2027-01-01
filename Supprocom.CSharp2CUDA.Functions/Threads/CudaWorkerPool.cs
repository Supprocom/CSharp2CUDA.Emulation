using System.Collections.Concurrent;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Pools background OS threads for multi-thread kernel launches so repeated launches reuse real OS threads
/// with default stack size instead of creating and joining fresh threads on every launch.
/// </summary>
internal static class CudaWorkerPool
{
    private const int IdleTimeoutMilliseconds = 5000;

    private static readonly ConcurrentStack<Worker> IdleWorkers = new();

    internal static void Run(CudaThread[] threads, Action<CudaThread> body, Action onStartFailure)
    {
        using var context = ExecutionContext.Capture();
        var batch = new Batch(body, context, threads.Length);
        var started = 0;

        try
        {
            foreach (var thread in threads)
            {
                Dispatch(batch, thread);
                started++;
            }
        }
        finally
        {
            if (started < threads.Length)
            {
                onStartFailure();
            }

            batch.WaitFor(started);
        }
    }

    private static void Dispatch(Batch batch, CudaThread thread)
    {
        while (IdleWorkers.TryPop(out var worker))
        {
            if (worker.TryAssign(batch, thread))
            {
                return;
            }
        }

        Worker.StartNew(batch, thread);
    }

    private sealed class Batch(Action<CudaThread> body, ExecutionContext? context, int total)
    {
        private readonly object _gate = new();
        private readonly int _total = total;
        private int _remaining = total;

        public void Execute(CudaThread thread)
        {
            if (context is not null)
            {
                ExecutionContext.Run(context, _ => body(thread), state: null);
                return;
            }

            body(thread);
        }

        public void CompleteOne()
        {
            if (Interlocked.Decrement(ref _remaining) == 0)
            {
                lock (_gate)
                {
                    Monitor.Pulse(_gate);
                }
            }
        }

        public void WaitFor(int started)
        {
            var unstarted = _total - started;
            if (unstarted > 0 && Interlocked.Add(ref _remaining, -unstarted) == 0)
            {
                return;
            }

            if (Volatile.Read(ref _remaining) == 0)
            {
                return;
            }

            lock (_gate)
            {
                while (Volatile.Read(ref _remaining) > 0)
                {
                    _ = Monitor.Wait(_gate);
                }
            }
        }
    }

    private sealed class Worker
    {
        private readonly object _gate = new();
        private (Batch Batch, CudaThread Thread)? _next;
        private bool _retired;

        public static void StartNew(Batch batch, CudaThread thread)
        {
            var worker = new Worker();
            var osThread = new Thread(() => worker.Loop(batch, thread)) { IsBackground = true };
            if (!ExecutionContext.IsFlowSuppressed())
            {
                using (ExecutionContext.SuppressFlow())
                {
                    osThread.Start();
                }
            }
            else
            {
                osThread.Start();
            }
        }

        public bool TryAssign(Batch batch, CudaThread thread)
        {
            lock (_gate)
            {
                if (_retired)
                {
                    return false;
                }

                _next = (batch, thread);
                Monitor.Pulse(_gate);
                return true;
            }
        }

        private void Loop(Batch initialBatch, CudaThread initialThread)
        {
            var batch = initialBatch;
            var thread = initialThread;

            while (true)
            {
                var succeeded = false;
                try
                {
                    batch.Execute(thread);
                    succeeded = true;
                }
                finally
                {
                    if (succeeded)
                    {
                        IdleWorkers.Push(this);
                    }

                    batch.CompleteOne();
                }

                lock (_gate)
                {
                    while (true)
                    {
                        if (_next is { } next)
                        {
                            (batch, thread) = next;
                            _next = null;
                            break;
                        }

                        // UGG override: UGG7001
                        // Why: idle worker threads exit after 5 seconds without work so unused OS thread stacks are reclaimed.
                        if (!Monitor.Wait(_gate, IdleTimeoutMilliseconds) && _next is null)
                        {
                            _retired = true;
                            return;
                        }
                    }
                }
            }
        }
    }
}
