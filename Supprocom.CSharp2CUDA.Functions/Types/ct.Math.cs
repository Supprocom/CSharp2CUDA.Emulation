namespace Supprocom.CSharp2CUDA.Functions;

public static partial class ct
{
    /// <summary>Adds two tiles of equal shape element-wise (integers wrap).</summary>
    /// <remarks>
    /// <para>Result: exact for integers (wrapping) and IEEE 754 nearest-even for floating-point.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::add</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::add")]
    public static tile<T, S> add<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.Add(a, b));

    /// <summary>Broadcast-adds <paramref name="x"/> and <paramref name="y"/> into shape <typeparamref name="SR"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (NumPy trailing-dimension broadcasting; incompatible shape throws <see cref="ArgumentException"/>).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::add</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::add")]
    public static tile<T, SR> add<T, SA, SB, SR>(in tile<T, SA> x, in tile<T, SB> y)
        where SA : struct, IShape
        where SB : struct, IShape
        where SR : struct, IShape =>
        BroadcastBinary<T, SA, SB, SR>(x, y, static (a, b) => TileArithmetic.Add(a, b));

    /// <summary>Offsets base pointer <paramref name="address"/> by each integer lane of <paramref name="offsets"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (replaces C++ <c>ptr + tile</c> because C# forbids generic operators with extra type parameters).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
    /// </remarks>
    [CudaName("cuda::tiles::add")]
    public static tile<ptr<T>, S> add<T, S>(ptr<T> address, in tile<int, S> offsets)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new ptr<T>[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = address + offsets[i];
        }

        return new tile<ptr<T>, S>(result);
    }

    /// <summary>Offsets each pointer lane of <paramref name="addresses"/> by the matching lane of <paramref name="offsets"/>.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5.</para>
    /// </remarks>
    [CudaName("cuda::tiles::add")]
    public static tile<ptr<T>, S> add<T, S>(in tile<ptr<T>, S> addresses, in tile<int, S> offsets)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new ptr<T>[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = addresses[i] + offsets[i];
        }

        return new tile<ptr<T>, S>(result);
    }

    /// <summary>Subtracts two tiles of equal shape element-wise (integers wrap).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::sub</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::sub")]
    public static tile<T, S> sub<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.Sub(a, b));

    /// <summary>Broadcast-subtracts <paramref name="y"/> from <paramref name="x"/> into shape <typeparamref name="SR"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (NumPy trailing-dimension broadcasting).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::sub</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::sub")]
    public static tile<T, SR> sub<T, SA, SB, SR>(in tile<T, SA> x, in tile<T, SB> y)
        where SA : struct, IShape
        where SB : struct, IShape
        where SR : struct, IShape =>
        BroadcastBinary<T, SA, SB, SR>(x, y, static (a, b) => TileArithmetic.Sub(a, b));

    /// <summary>Multiplies two tiles of equal shape element-wise (integers wrap).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::mul</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::mul")]
    public static tile<T, S> mul<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.Mul(a, b));

    /// <summary>Broadcast-multiplies <paramref name="x"/> and <paramref name="y"/> into shape <typeparamref name="SR"/>.</summary>
    /// <remarks>
    /// <para>Result: exact (NumPy trailing-dimension broadcasting).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::mul</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::mul")]
    public static tile<T, SR> mul<T, SA, SB, SR>(in tile<T, SA> x, in tile<T, SB> y)
        where SA : struct, IShape
        where SB : struct, IShape
        where SR : struct, IShape =>
        BroadcastBinary<T, SA, SB, SR>(x, y, static (a, b) => TileArithmetic.Mul(a, b));

    /// <summary>Divides element-wise (C truncation toward zero for integers; zero throws <see cref="DivideByZeroException"/>; signed overflow wraps).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::truediv</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::truediv")]
    public static tile<T, S> truediv<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.Div(a, b));

    /// <summary>Performs element-wise floor division (rounds toward negative infinity; zero throws <see cref="DivideByZeroException"/>; signed overflow wraps).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::floordiv</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::floordiv")]
    public static tile<T, S> floordiv<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.FloorDiv(a, b));

    /// <summary>Performs element-wise ceiling division (rounds toward positive infinity; zero throws <see cref="DivideByZeroException"/>; signed overflow wraps).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::cdiv</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::cdiv")]
    public static tile<T, S> cdiv<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.CeilDiv(a, b));

    /// <summary>Performs element-wise ceiling division (API reference spelling of <see cref="cdiv{T, S}"/>).</summary>
    /// <remarks>
    /// <para>Result: exact (zero throws <see cref="DivideByZeroException"/>; signed overflow wraps, disclosed vs CUDA Tile C++ API v13.5 UB).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::ceildiv</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::ceildiv")]
    public static tile<T, S> ceildiv<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.CeilDiv(a, b));

    /// <summary>Performs element-wise remainder using C truncation-toward-zero semantics.</summary>
    /// <remarks>
    /// <para>Result: exact (zero throws <see cref="DivideByZeroException"/>; signed <c>min % -1</c> returns 0).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::mod</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::mod")]
    public static tile<T, S> mod<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.Mod(a, b));

    /// <summary>Returns the upper N bits of the 2N-bit integer product element-wise (unsigned reinterpret rule for signed integers per API v13.5).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::mulhi</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::mulhi")]
    public static tile<T, S> mulhi<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.MulHi(a, b));

    /// <summary>Raises <paramref name="x"/> to the power <paramref name="y"/> element-wise using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::pow")]
    public static tile<T, S> pow<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.ApplyBinaryMath(a, b, TileArithmetic.PowF, TileArithmetic.PowD));

    /// <summary>Raises <paramref name="x"/> to the integer power <paramref name="exponent"/> element-wise using binary exponentiation.</summary>
    /// <remarks>
    /// <para>Result: binary exponentiation using wrapping multiplication for integers and type arithmetic for floating-point.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::powi</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::powi")]
    public static tile<T, S> powi<T, S>(in tile<T, S> x, in tile<int, S> exponent)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileArithmetic.PowI(x[i], exponent[i]);
        }

        return new tile<T, S>(result);
    }

    /// <summary>Computes element-wise two-argument arctangent <c>atan2(y, x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::atan2</c>; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::atan2")]
    public static tile<T, S> atan2<T, S>(in tile<T, S> y, in tile<T, S> x)
        where S : struct, IShape =>
        MapBinary(y, x, static (a, b) => TileArithmetic.ApplyBinaryMath(a, b, TileArithmetic.Atan2F, TileArithmetic.Atan2D));

    /// <summary>Computes element-wise minimum (suppresses single NaN by default).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::minimum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::minimum")]
    public static tile<T, S> minimum<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.MinMax(a, b, isMax: false, nan_propagation_mode.suppress_nan));

    /// <summary>Computes element-wise minimum with an explicit NaN propagation mode.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::minimum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::minimum")]
    public static tile<T, S> minimum<T, S>(in tile<T, S> x, in tile<T, S> y, nan_propagation_mode nanMode)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileArithmetic.MinMax(x[i], y[i], isMax: false, nanMode);
        }

        return new tile<T, S>(result);
    }

    /// <summary>Computes element-wise maximum (suppresses single NaN by default).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::maximum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::maximum")]
    public static tile<T, S> maximum<T, S>(in tile<T, S> x, in tile<T, S> y)
        where S : struct, IShape =>
        MapBinary(x, y, static (a, b) => TileArithmetic.MinMax(a, b, isMax: true, nan_propagation_mode.suppress_nan));

    /// <summary>Computes element-wise maximum with an explicit NaN propagation mode.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::maximum</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::maximum")]
    public static tile<T, S> maximum<T, S>(in tile<T, S> x, in tile<T, S> y, nan_propagation_mode nanMode)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileArithmetic.MinMax(x[i], y[i], isMax: true, nanMode);
        }

        return new tile<T, S>(result);
    }

    /// <summary>Computes element-wise <c>exp(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::exp")]
    public static tile<T, S> exp<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.ExpF, TileArithmetic.ExpD));

    /// <summary>Computes element-wise <c>exp2(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::exp2")]
    public static tile<T, S> exp2<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.Exp2F, TileArithmetic.Exp2D));

    /// <summary>Computes element-wise <c>log(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::log")]
    public static tile<T, S> log<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.LogF, TileArithmetic.LogD));

    /// <summary>Computes element-wise <c>log2(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::log2")]
    public static tile<T, S> log2<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.Log2F, TileArithmetic.Log2D));

    /// <summary>Computes element-wise square root.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; IEEE 754.</para>
    /// </remarks>
    [CudaName("cuda::tiles::sqrt")]
    public static tile<T, S> sqrt<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, MathF.Sqrt, Math.Sqrt));

    /// <summary>Computes element-wise reciprocal square root using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::rsqrt")]
    public static tile<T, S> rsqrt<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.RsqrtF, TileArithmetic.RsqrtD));

    /// <summary>Computes element-wise <c>sin(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::sin")]
    public static tile<T, S> sin<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.SinF, TileArithmetic.SinD));

    /// <summary>Computes element-wise <c>cos(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::cos")]
    public static tile<T, S> cos<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.CosF, TileArithmetic.CosD));

    /// <summary>Computes element-wise <c>tan(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::tan")]
    public static tile<T, S> tan<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.TanF, TileArithmetic.TanD));

    /// <summary>Computes element-wise <c>sinh(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::sinh")]
    public static tile<T, S> sinh<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.SinhF, TileArithmetic.SinhD));

    /// <summary>Computes element-wise <c>cosh(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::cosh")]
    public static tile<T, S> cosh<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.CoshF, TileArithmetic.CoshD));

    /// <summary>Computes element-wise <c>tanh(x)</c> using CORE-MATH.</summary>
    /// <remarks>
    /// <para>Result: no bound documented; correctly rounded here (Half/BFloat16 round the float result once).</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CORE-MATH.</para>
    /// </remarks>
    [CudaName("cuda::tiles::tanh")]
    public static tile<T, S> tanh<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, TileArithmetic.TanhF, TileArithmetic.TanhD));

    /// <summary>Negates each element (integers wrap).</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::negative</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::negative")]
    public static tile<T, S> negative<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.Negate(a));

    /// <summary>Rounds each element toward negative infinity.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::floor</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::floor")]
    public static tile<T, S> floor<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, MathF.Floor, Math.Floor));

    /// <summary>Rounds each element toward positive infinity.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Programming Guide, "Writing Tile Kernels"; CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::ceil</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::ceil")]
    public static tile<T, S> ceil<T, S>(in tile<T, S> x)
        where S : struct, IShape =>
        MapUnary(x, static a => TileArithmetic.ApplyUnaryMath(a, MathF.Ceiling, Math.Ceiling));

    /// <summary>Tests each element for positive or negative infinity.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::isinf</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::isinf")]
    public static tile<bool, S> isinf<T, S>(in tile<T, S> x)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new bool[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileArithmetic.IsInf(x[i]);
        }

        return new tile<bool, S>(result);
    }

    /// <summary>Tests each element for NaN.</summary>
    /// <remarks>
    /// <para>Result: exact.</para>
    /// <para>Source: CUDA Tile C++ API Reference v13.5, <c>cuda::tiles::isnan</c>.</para>
    /// </remarks>
    [CudaName("cuda::tiles::isnan")]
    public static tile<bool, S> isnan<T, S>(in tile<T, S> x)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new bool[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = TileArithmetic.IsNan(x[i]);
        }

        return new tile<bool, S>(result);
    }

    private static tile<T, S> MapUnary<T, S>(in tile<T, S> x, Func<T, T> op)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(x[i]);
        }

        return new tile<T, S>(result);
    }

    private static tile<T, S> MapBinary<T, S>(in tile<T, S> x, in tile<T, S> y, Func<T, T, T> op)
        where S : struct, IShape
    {
        var count = TileShape.Count<S>();
        var result = new T[count];
        for (var i = 0; i < count; i++)
        {
            result[i] = op(x[i], y[i]);
        }

        return new tile<T, S>(result);
    }

    private static tile<T, SR> BroadcastBinary<T, SA, SB, SR>(in tile<T, SA> x, in tile<T, SB> y, Func<T, T, T> op)
        where SA : struct, IShape
        where SB : struct, IShape
        where SR : struct, IShape
    {
        var dimsA = TileShape.Dims<SA>();
        var dimsB = TileShape.Dims<SB>();
        var expected = TileShape.BroadcastDims(dimsA, dimsB, nameof(y));
        TileShape.ValidateSameShape<SR>(expected, nameof(y));
        var stridesA = TileShape.Strides(dimsA);
        var stridesB = TileShape.Strides(dimsB);
        var count = TileShape.Count<SR>();
        var result = new T[count];
        var outCoords = new int[expected.Length];
        for (var i = 0; i < count; i++)
        {
            TileShape.Unravel(i, expected, outCoords);
            var ia = TileShape.BroadcastSourceIndex(outCoords, expected.Length, dimsA, stridesA);
            var ib = TileShape.BroadcastSourceIndex(outCoords, expected.Length, dimsB, stridesB);
            result[i] = op(x[ia], y[ib]);
        }

        return new tile<T, SR>(result);
    }
}
