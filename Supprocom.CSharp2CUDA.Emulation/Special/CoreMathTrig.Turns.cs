namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

// An addition to the reduction ported from CORE-MATH (the other parts of this class, with their license).
internal static partial class CoreMathTrig
{
    // UGG override: UGG7001
    // Why: these are the places of k/2^13 in a 128-bit fraction of a turn.
    private const int
        TurnShift = 115; // 128 - 13

    // x / (2 pi) modulo 1 as a 128-bit fraction, for a finite x >= 2.
    internal static UInt128 Turns(double x)
    {
        var k = ReduceLargeAccurate(out var rest, out var negative, x);
        var whole = (UInt128)k << TurnShift;
        return negative ? whole - rest : whole + rest;
    }
}
