using System.Numerics;

namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>
/// The barrier and the collective calls of a block, a cluster or the grid. Everything is changed under the runtime lock.
/// </summary>
/// <param name="runtime">The launch.</param>
/// <param name="name">CUDA's name of the group's type, for the errors.</param>
/// <param name="level">Which of a thread's arrivals count here.</param>
internal sealed class GroupMeetings(ClusterRuntime runtime, string name, GroupLevel level)
{
    private readonly List<ClusterRuntime.ArrivalWaitMeeting> _waiters = [];
    private readonly List<ClusterRuntime.SubGroupMeeting> _meetings = [];

    /// <summary>Gets the threads of the group. Those of a block come in the order of their index.</summary>
    public List<CudaThread> Members { get; } = [];

    public int Live { get; private set; }

    public void StartWave()
    {
        _waiters.Clear();
        _meetings.Clear();
        Live = Members.Count;
    }

    /// <summary>Completes what only waited for a thread that has just finished.</summary>
    public void RemoveThread()
    {
        Live--;
        CompleteWaiters();
        CompleteMeetings();
    }

    public long Arrive(CudaThread thread)
    {
        lock (runtime.Gate)
        {
            runtime.ThrowIfStopped();
            ref var arrival = ref thread.ArrivalAt(level);
            if (arrival.IsPending)
            {
                throw new InvalidOperationException(
                    $"{name}.barrier_arrive cannot be called again before waiting on the previous arrival token.");
            }

            arrival = new CudaThread.Arrival(arrival.Round + 1, IsPending: true);
            CompleteWaiters();
            return arrival.Round;
        }
    }

    public void Wait(CudaThread thread, long round, int ownerId, int waveId, string call)
    {
        lock (runtime.Gate)
        {
            runtime.ThrowIfStopped();
            ref var arrival = ref thread.ArrivalAt(level);
            if (round <= 0
                || ownerId != thread.GlobalId
                || waveId != runtime.WaveId
                || arrival != new CudaThread.Arrival(round, IsPending: true))
            {
                throw new InvalidOperationException($"Invalid or already consumed {name}.arrival_token passed to {call}.");
            }

            arrival = arrival with { IsPending = false };
        }

        _ = runtime.Meet(
            thread,
            () =>
            {
                var meeting = new ClusterRuntime.ArrivalWaitMeeting(call, round, thread.Block);
                _waiters.Add(meeting);
                return meeting;
            },
            _ => CompleteWaiters());
    }

    /// <summary>Brings a value to the meeting of a group of threads, and waits for the others.</summary>
    public ClusterRuntime.SubGroupExchange<T> Exchange<T>(
        in CooperativeRuntime.GroupDescriptor group,
        string call,
        T value,
        bool recordValue = true)
    {
        var (thread, key, rank, memberCount) = (group.Thread, group.Key, group.Rank, group.MemberCount);
        return runtime.Meet(
            thread,
            () =>
            {
                var exchange = Find(call, key, () => new ClusterRuntime.SubGroupExchange<T>(call, key, memberCount));
                if (recordValue)
                {
                    exchange.Record(rank, value);
                }

                return exchange;
            },
            _ => CompleteMeetings());
    }

    /// <summary>Returns the group's copy, and whether the calling thread is the first to ask for this one.</summary>
    public (ClusterRuntime.MemcpyMeeting Meeting, bool IsFirst) EnterMemcpy(
        in CooperativeRuntime.GroupDescriptor group,
        nint destination,
        nint source,
        nuint bytes)
    {
        const string call = "cooperative_groups::memcpy_async";
        var (key, memberCount) = (group.Key, group.MemberCount);
        lock (runtime.Gate)
        {
            runtime.ThrowIfStopped();
            var meeting = Find(call, key, () => new ClusterRuntime.MemcpyMeeting(call, key, memberCount));
            return (meeting, bytes > 0 && meeting.Seen.Add((destination, source, bytes)));
        }
    }

    /// <summary>Waits until every thread of the group has made its copy.</summary>
    public void JoinMemcpy(CudaThread thread, ClusterRuntime.MemcpyMeeting meeting) =>
        _ = runtime.Meet(thread, () => meeting, _ => CompleteMeetings());

    public IEnumerable<string> DescribeBarrier(ThreadBlock block) =>
        _waiters
            .Where(waiter => waiter.Block == block)
            .Select(static waiter => $"{waiter.Arrived.Count} thread(s) in {waiter.Call}");

    public IEnumerable<string> DescribeCollectives(ThreadBlock block) =>
        _meetings
            .Select(meeting => (meeting.Call, Count: meeting.Arrived.Count(thread => thread.Block == block)))
            .Where(static entry => entry.Count > 0)
            .Select(static entry => $"{entry.Count} thread(s) in {entry.Call}");

    private T Find<T>(string call, GroupKey key, Func<T> create)
        where T : ClusterRuntime.SubGroupMeeting
    {
        var found = _meetings.OfType<T>().FirstOrDefault(other =>
            other.Key == key && string.Equals(other.Call, call, StringComparison.Ordinal));
        if (found is null)
        {
            found = create();
            _meetings.Add(found);
        }

        return found;
    }

    private void CompleteWaiters()
    {
        if (_waiters.Count == 0)
        {
            return;
        }

        var least = long.MaxValue;
        foreach (var thread in Members)
        {
            least = thread.IsLive ? Math.Min(least, thread.ArrivalAt(level).Round) : least;
        }

        Complete(_waiters, waiter => waiter.TargetRound <= least);
    }

    private void CompleteMeetings() =>
        Complete(_meetings, meeting => meeting.Arrived.Count == meeting.Key.Kind switch
        {
            GroupKind.Tile => CountLive(meeting.Key.Start, (int)meeting.Key.MaskOrSize),
            GroupKind.Coalesced => BitOperations.PopCount(
                meeting.Key.MaskOrSize & Members[0].Block.LiveLanes(meeting.Key.Warp)),
            _ => Live,
        });

    private void Complete<T>(List<T> meetings, Func<T, bool> isComplete)
        where T : Meeting
    {
        for (var i = meetings.Count - 1; i >= 0; i--)
        {
            var meeting = meetings[i];
            if (isComplete(meeting))
            {
                meetings.RemoveAt(i);
                runtime.CompleteWaiting(meeting.Arrived);
            }
        }
    }

    private int CountLive(int start, int size)
    {
        var count = 0;
        for (var i = start; i < start + size; i++)
        {
            count += Members[i].IsLive ? 1 : 0;
        }

        return count;
    }
}
