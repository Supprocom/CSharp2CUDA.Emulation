namespace Supprocom.CSharp2CUDA.Emulation.Special;

// Sine and cosine in double-double of an angle given as a 128-bit fraction of a turn (DLMF 4.19).
internal static class Circle
{
    // UGG override: UGG7001
    // Why: these are the places of the quarter and the eighth turn in a 128-bit fraction of a turn.
    private const int
        QuarterShift = 126, // a quarter turn is 2^126
        EighthShift = 125, // an eighth turn is 2^125
        FractionShift = -128, // the exponent of one unit of the fraction
        QuarterMask = 3, // four quarters in a turn
        FirstQuarter = 1, // from 90 degrees
        SecondQuarter = 2, // from 180 degrees
        PowerStep = 2; // each series takes every second power

    // UGG override: UGG7001
    // Why: a series term below this can't change the result's double.
    private const double
        NegligibleTerm = 8.077935669463161e-28; // 2^-90

    public static void SinCos(UInt128 turn, out DoubleWord sine, out DoubleWord cosine)
    {
        // The nearest quarter turn, and what is left of the angle, at most an eighth turn either way.
        var quarter = (int)((turn + (UInt128.One << EighthShift)) >> QuarterShift) & QuarterMask;
        var rest = (Int128)(turn - ((UInt128)(uint)quarter << QuarterShift));
        var high = (double)rest;
        var low = (double)(rest - (Int128)high);
        var scale = Scaled.PowerOfTwo(FractionShift);
        var angle = DoubleWord.Renormalized(high, low).Times(scale) * (Constants.Pi + Constants.Pi);

        var square = angle * angle;
        var sineSum = angle;
        var sineTerm = angle;
        var cosineSum = DoubleWord.Of(1);
        var cosineTerm = cosineSum;
        for (var n = 1; Math.Abs(cosineTerm.High) > NegligibleTerm; n += PowerStep)
        {
            cosineTerm = -(cosineTerm * square) / ((double)n * (n + 1));
            cosineSum += cosineTerm;
            sineTerm = -(sineTerm * square) / ((double)(n + 1) * (n + 2));
            sineSum += sineTerm;
        }

        (sine, cosine) = quarter switch
        {
            0 => (sineSum, cosineSum),
            FirstQuarter => (cosineSum, -sineSum),
            SecondQuarter => (-sineSum, -cosineSum),
            _ => (-cosineSum, sineSum),
        };
    }
}
