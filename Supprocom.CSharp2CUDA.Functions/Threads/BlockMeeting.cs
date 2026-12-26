namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>A __syncthreads call of all threads of a block.</summary>
internal sealed class BlockMeeting(string call) : Meeting(call)
{
    /// <summary>Gets or sets the number of arrived threads whose predicate isn't zero.</summary>
    public int Nonzero { get; set; }
}
