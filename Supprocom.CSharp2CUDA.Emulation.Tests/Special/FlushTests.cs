using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests.Special;

/// <summary>Each -ftz=true member is the -ftz=false one between two flushes.</summary>
public class FlushTests
{
    private static readonly float[] Values =
    [
        0, float.Epsilon, MathF.BitDecrement(1.17549435e-38f), 1.17549435e-38f, 3e-38f, 1e-30f, 1e-13f, 0.25f, 0.75f, 1,
        1.5f, 2, 3, 9.2f, 13.5f, 40, 90, float.MaxValue, float.PositiveInfinity, float.NaN,
    ];

    private static float Flush(float x) => float.IsSubnormal(x) ? MathF.CopySign(0, x) : x;

    private static void Check(Func<float, float> kept, Func<float, float> flushed)
    {
        foreach (var x in Values.Concat(Values.Select(value => -value)))
        {
            Assert.Equal(
                BitConverter.SingleToInt32Bits(Flush(kept(Flush(x)))), BitConverter.SingleToInt32Bits(flushed(x)));
        }
    }

    [Fact]
    public void OneArgument()
    {
        Check(CudaFloat.rcbrtf, CudaFloatFtz.rcbrtf);
        Check(CudaFloat.normcdff, CudaFloatFtz.normcdff);
        Check(CudaFloat.normcdfinvf, CudaFloatFtz.normcdfinvf);
        Check(CudaFloat.erfinvf, CudaFloatFtz.erfinvf);
        Check(CudaFloat.erfcinvf, CudaFloatFtz.erfcinvf);
        Check(CudaFloat.erfcxf, CudaFloatFtz.erfcxf);
        Check(CudaFloat.cyl_bessel_i0f, CudaFloatFtz.cyl_bessel_i0f);
        Check(CudaFloat.cyl_bessel_i1f, CudaFloatFtz.cyl_bessel_i1f);
        Check(CudaFloat.j0f, CudaFloatFtz.j0f);
        Check(CudaFloat.j1f, CudaFloatFtz.j1f);
        Check(CudaFloat.y0f, CudaFloatFtz.y0f);
        Check(CudaFloat.y1f, CudaFloatFtz.y1f);
    }

    [Fact]
    public void SeveralArguments()
    {
        foreach (var y in Values)
        {
            Check(x => CudaFloat.rhypotf(x, Flush(y)), x => CudaFloatFtz.rhypotf(x, y));
            Check(x => CudaFloat.norm3df(x, Flush(y), Flush(y)), x => CudaFloatFtz.norm3df(x, y, y));
            Check(x => CudaFloat.norm4df(Flush(y), x, Flush(y), Flush(y)), x => CudaFloatFtz.norm4df(y, x, y, y));
            Check(x => CudaFloat.rnorm3df(Flush(y), Flush(y), x), x => CudaFloatFtz.rnorm3df(y, y, x));
            Check(x => CudaFloat.rnorm4df(Flush(y), Flush(y), Flush(y), x), x => CudaFloatFtz.rnorm4df(y, y, y, x));
            Check(x => CudaFloat.normf(2, [x, Flush(y)]), x => CudaFloatFtz.normf(2, [x, y]));
            Check(x => CudaFloat.rnormf(2, [x, Flush(y)]), x => CudaFloatFtz.rnormf(2, [x, y]));
        }

        foreach (var n in (int[])[0, 1, 2, 7])
        {
            Check(x => CudaFloat.jnf(n, x), x => CudaFloatFtz.jnf(n, x));
            Check(x => CudaFloat.ynf(n, x), x => CudaFloatFtz.ynf(n, x));
        }
    }
}
