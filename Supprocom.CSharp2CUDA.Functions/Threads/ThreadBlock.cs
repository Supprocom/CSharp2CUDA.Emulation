using System.Runtime.ExceptionServices;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// Runs a launch: a real thread for every thread of a block, and the same threads for one block after another.
/// It holds what the threads wait for, so that it sees when none of them can go on.
/// </summary>
internal sealed class ThreadBlock : IDisposable
{
    // A warp has a thread for every bit of a mask.
    public const int WarpSize = sizeof(uint) * 8;

    private readonly Lock _gate = new();
    private readonly Action _kernel;
    private readonly CudaThread[] _threads;
    private readonly List<WarpMeeting>[] _warpMeetings;
    private readonly uint[] _liveLanes;
    private readonly Meeting _nextBlock = new("the next block");
    private BlockMeeting? _blockMeeting;
    private Exception? _failure;
    private int _live;
    private int _waiting;
    private bool _finished;

    private ThreadBlock(dim3 grid, dim3 block, int sharedBytes, Action kernel)
    {
        GridDim = grid;
        BlockDim = block;
        Shared = new SharedArea(sharedBytes);
        _kernel = kernel;

        var threadCount = checked((int)((ulong)block.x * block.y * block.z));
        _threads = new CudaThread[threadCount];
        for (var i = 0; i < _threads.Length; i++)
        {
            var index = (uint)i;
            var threadIdx = new uint3
            {
                x = index % block.x,
                y = index / block.x % block.y,
                z = index / block.x / block.y,
            };
            _threads[i] = new CudaThread(this, i, threadIdx);
        }

        var warps = (_threads.Length + WarpSize - 1) / WarpSize;
        _liveLanes = new uint[warps];
        _warpMeetings = [.. Enumerable.Range(0, warps).Select(_ => new List<WarpMeeting>())];

        ReviveThreads();
    }

    public dim3 GridDim { get; }

    public dim3 BlockDim { get; }

    /// <summary>Gets blockIdx of the block that runs now.</summary>
    public uint3 BlockIdx { get; private set; }

    public SharedArea Shared { get; }

    public static void Run(dim3 grid, dim3 block, int sharedBytes, Action kernel)
    {
        Accept(grid, nameof(grid));
        Accept(block, nameof(block));
        using var launch = new ThreadBlock(grid, block, sharedBytes, kernel);
        launch.RunThreads();
        if (launch._failure is { } failure)
        {
            ExceptionDispatchInfo.Throw(failure);
        }
    }

    // CUDA rejects a launch with a component of 0, which is what default(dim3) has.
    private static void Accept(dim3 size, string parameter)
    {
        if (size.x == 0 || size.y == 0 || size.z == 0)
        {
            throw new ArgumentException(
                $"A grid or block can't have a component of 0: ({size.x}, {size.y}, {size.z}).", parameter);
        }
    }

    /// <summary>Ends a thread's wait or spin when the launch has failed elsewhere.</summary>
    public void ThrowIfStopped()
    {
        if (Volatile.Read(ref _failure) is not null)
        {
            throw new OperationCanceledException("The launch stopped because of an error in one of its threads.");
        }
    }

    /// <summary>Aborts the launch and wakes every waiting thread so all of them exit.</summary>
    public void Trap(CudaThread thread)
    {
        var error = new InvalidOperationException(
            $"Kernel aborted by __trap() in block ({BlockIdx.x}, {BlockIdx.y}, {BlockIdx.z}), " +
            $"thread ({thread.ThreadIdx.x}, {thread.ThreadIdx.y}, {thread.ThreadIdx.z}).");
        Stop(error);
        throw error;
    }

    /// <summary>The lanes of a warp whose threads haven't finished.</summary>
    public uint LiveLanes(int warp) => Volatile.Read(ref _liveLanes[warp]);

    /// <summary>Waits until every thread of the block that hasn't finished is in the same call.</summary>
    public BlockMeeting MeetBlock(CudaThread thread, string call, bool predicate)
    {
        BlockMeeting meeting;
        lock (_gate)
        {
            ThrowIfStopped();
            meeting = _blockMeeting ??= new BlockMeeting(call);
            if (!string.Equals(meeting.Call, call, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"{call} meets {meeting.Call}: all threads of a block have to reach the same call.");
            }

            meeting.Nonzero += predicate ? 1 : 0;
            Join(thread, meeting);
            CompleteBlockMeeting();
            StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
        return meeting;
    }

    /// <summary>Waits until every lane of the mask whose thread hasn't finished is in the same call.</summary>
    public WarpExchange<T> MeetWarp<T>(CudaThread thread, string call, uint mask, T value)
        where T : unmanaged
    {
        WarpExchange<T> exchange;
        lock (_gate)
        {
            ThrowIfStopped();
            var bit = 1u << thread.Lane;
            if ((mask & bit) == 0)
            {
                throw new InvalidOperationException(
                    $"{call}: lane {thread.Lane} calls with mask 0x{mask:X8}, which doesn't name it.");
            }

            // Meetings of one warp with overlapping masks may wait side by side: lanes that the others already
            // wait for in a later call can be in an earlier one of their own. Those that can't complete at all
            // end as a deadlock.
            var pending = _warpMeetings[thread.Warp];
            var joined = pending.OfType<WarpExchange<T>>().FirstOrDefault(other =>
                other.Mask == mask && string.Equals(other.Call, call, StringComparison.Ordinal));
            if (joined is null)
            {
                joined = new WarpExchange<T>(call, mask);
                pending.Add(joined);
            }

            exchange = joined;
            exchange.Lanes |= bit;
            exchange.Values[thread.Lane] = value;
            Join(thread, exchange);
            CompleteWarpMeeting(thread.Warp, exchange);
            StopIfDeadlocked();
        }

        thread.Wait();
        ThrowIfStopped();
        return exchange;
    }

    public void Dispose()
    {
        foreach (var thread in _threads)
        {
            thread.Dispose();
        }

    }

    private void RunThreads()
    {
        var running = new List<Thread>(_threads.Length);
        try
        {
            foreach (var thread in _threads)
            {
                var runner = new Thread(() => RunBlocks(thread)) { IsBackground = true };
                runner.Start();
                running.Add(runner);
            }
        }
        finally
        {
            // The system can refuse a thread. Those already running would wait for it for ever.
            if (running.Count < _threads.Length)
            {
                Stop(new InvalidOperationException("Not every thread of the block could be started."));
            }

            running.ForEach(runner => runner.Join());
        }
    }

    private void RunBlocks(CudaThread thread)
    {
        CudaThread.Running = thread;
        while (!Volatile.Read(ref _finished))
        {
            try
            {
                // A task run on this thread keeps what the kernel throws, for the launching thread to throw.
                var run = new Task(_kernel);
                run.RunSynchronously(TaskScheduler.Default);
                if (run.Exception is { } thrown)
                {
                    Stop(thrown.InnerExceptions[0]);
                }
            }
            finally
            {
                DeviceHeap.FreeAlloca();
            }

            if (!Exit(thread))
            {
                return;
            }
        }
    }

    // Returns whether the thread has another block to run; waits until that block starts.
    private bool Exit(CudaThread thread)
    {
        lock (_gate)
        {
            if (_failure is not null)
            {
                return false;
            }

            _live--;
            _liveLanes[thread.Warp] &= ~(1u << thread.Lane);
            CompleteBlockMeeting();
            var pending = _warpMeetings[thread.Warp];
            for (var i = pending.Count - 1; i >= 0; i--)
            {
                CompleteWarpMeeting(thread.Warp, pending[i]);
            }

            if (_live == 0)
            {
                StartNextBlock();
                return !_finished;
            }

            thread.WaitsFor = _nextBlock;
            _nextBlock.Arrived.Add(thread);
            StopIfDeadlocked();
        }

        thread.Wait();
        return Volatile.Read(ref _failure) is null && !Volatile.Read(ref _finished);
    }

    private void StartNextBlock()
    {
        var (x, y, z) = (BlockIdx.x + 1, BlockIdx.y, BlockIdx.z);
        if (x == GridDim.x)
        {
            (x, y) = (0, y + 1);
        }

        if (y == GridDim.y)
        {
            (y, z) = (0, z + 1);
        }

        Volatile.Write(ref _finished, z == GridDim.z);
        if (!_finished)
        {
            BlockIdx = new uint3 { x = x, y = y, z = z };
            Shared.StartBlock();
            ReviveThreads();
        }

        Wake(_nextBlock);
    }

    private void ReviveThreads()
    {
        _live = _threads.Length;
        foreach (var thread in _threads)
        {
            _liveLanes[thread.Warp] |= 1u << thread.Lane;
        }
    }

    private void Join(CudaThread thread, Meeting meeting)
    {
        thread.WaitsFor = meeting;
        meeting.Arrived.Add(thread);
        _waiting++;
    }

    private void CompleteBlockMeeting()
    {
        if (_blockMeeting is { } meeting && meeting.Arrived.Count == _live)
        {
            _blockMeeting = null;
            _waiting -= meeting.Arrived.Count;
            meeting.Arrived.ForEach(Wake);
        }
    }

    private void CompleteWarpMeeting(int warp, WarpMeeting meeting)
    {
        if (meeting.Lanes == (meeting.Mask & _liveLanes[warp]))
        {
            _warpMeetings[warp].Remove(meeting);
            _waiting -= meeting.Arrived.Count;
            meeting.Arrived.ForEach(Wake);
        }
    }

    private static void Wake(Meeting meeting)
    {
        meeting.Arrived.ForEach(Wake);
        meeting.Arrived.Clear();
    }

    private static void Wake(CudaThread thread)
    {
        thread.WaitsFor = null;
        thread.Signal();
    }

    // Complete meetings leave at once, so if every unfinished thread waits, none of them ever goes on.
    private void StopIfDeadlocked()
    {
        if (_live > 0 && _waiting == _live && _failure is null)
        {
            var waits = new List<string>();
            if (_blockMeeting is { } block)
            {
                waits.Add($"{block.Arrived.Count} thread(s) in {block.Call}");
            }

            for (var warp = 0; warp < _warpMeetings.Length; warp++)
            {
                waits.AddRange(_warpMeetings[warp].Select(meeting =>
                    $"lanes 0x{meeting.Lanes:X8} of warp {warp} in {meeting.Call} " +
                    $"with mask 0x{meeting.Mask:X8}"));
            }

            Stop(new InvalidOperationException(
                $"Deadlock in block ({BlockIdx.x}, {BlockIdx.y}, {BlockIdx.z}): every thread that hasn't finished " +
                $"waits, and no call can complete: {string.Join("; ", waits)}."));
        }
    }

    // Keeps the first error and wakes every waiting thread, so that all of them end.
    private void Stop(Exception exception)
    {
        lock (_gate)
        {
            if (_failure is null)
            {
                Volatile.Write(ref _failure, exception);
                foreach (var thread in _threads.Where(thread => thread.WaitsFor is not null))
                {
                    Wake(thread);
                }
            }
        }
    }
}
