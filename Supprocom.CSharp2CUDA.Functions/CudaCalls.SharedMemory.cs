using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

public static partial class CudaCalls
{
    /// <summary>The <c>__shared__</c> array of this name in the calling method, one for all threads of a block.</summary>
    /// <param name="name">The name of the variable.</param>
    /// <param name="length">The number of elements.</param>
    /// <param name="file">Filled in by the compiler.</param>
    /// <param name="member">Filled in by the compiler.</param>
    /// <remarks>
    /// <para>
    /// <c>__shared__ int hist[256];</c> is <c>Span&lt;int&gt; hist = CudaCalls.sharedArray&lt;int&gt;("hist", 256);</c>.
    /// The name, the source file and the method tell variables apart; asking for one with another type or length
    /// throws <see cref="InvalidOperationException"/>. Local functions, lambdas and overloads of one method
    /// count as that method, so their variables need different names. It starts at an address that is a multiple of 16. CUDA
    /// leaves its contents at the start of a block undefined; here they are zero.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "__shared__ Memory".</para>
    /// </remarks>
    [CudaName("__shared__")]
    public static Span<T> sharedArray<T>(
        string name,
        int length,
        [CallerFilePath] string file = "",
        [CallerMemberName] string member = "")
        where T : unmanaged =>
        CudaThread.Current.Block.Shared.Get<T>((name, file, member), length);

    /// <summary>The single <c>__shared__</c> variable of this name in the calling method.</summary>
    /// <param name="name">The name of the variable.</param>
    /// <param name="file">Filled in by the compiler.</param>
    /// <param name="member">Filled in by the compiler.</param>
    /// <remarks>
    /// <para>
    /// <c>__shared__ int n;</c> is <c>ref int n = ref CudaCalls.shared&lt;int&gt;("n");</c>. It is an array of length 1
    /// to <c>sharedArray</c>. Local functions, lambdas and
    /// overloads of one method count as that method, so their variables need different names.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "__shared__ Memory".</para>
    /// </remarks>
    [CudaName("__shared__")]
    public static ref T shared<T>(
        string name,
        [CallerFilePath] string file = "",
        [CallerMemberName] string member = "")
        where T : unmanaged =>
        ref MemoryMarshal.GetReference(CudaThread.Current.Block.Shared.Get<T>((name, file, member), 1));

    /// <summary>The dynamic shared memory of the block, as many elements as fit in the bytes given at launch.</summary>
    /// <remarks>
    /// <para>
    /// Every call gives the same memory, as <c>extern __shared__</c> arrays do. CUDA leaves its contents at the
    /// start of a block undefined; here they are zero.
    /// </para>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, C++ Language Extensions, "__shared__ Memory".</para>
    /// </remarks>
    [CudaName("extern __shared__")]
    public static Span<T> sharedDynamic<T>()
        where T : unmanaged =>
        CudaThread.Current.Block.Shared.Dynamic<T>();
}
