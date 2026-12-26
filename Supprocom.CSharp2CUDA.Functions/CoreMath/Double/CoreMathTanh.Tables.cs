/* Correctly rounded hyperbolic tangent function for binary64 values.

Copyright (c) 2023-2026 Alexei Sibidanov, Cyprien Peignier, Paul Zimmermann

Alexei Sibidanov designed the original algorithm, while Cyprien Peignier and
Paul Zimmermann extended the fma formula for |x0| <= 0x1.d12ed0af1a27fp-27,
and improved the minimax polynomial for x0 <= |x| < 0.25.

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// ported to C# from src/binary64/tanh/tanh.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathTanh
{
    private static ReadOnlySpan<double> ZeroCoefficients =>
    [
        -0.3333333333333333, -1.8503717077079184e-17,
        0.13333333333333333, 1.8503716978873156e-18,
        -0.05396825396825397, 2.555280216203743e-18,
        0.021869488536155203, -1.7506565827004166e-19,
        -0.008863235529902196, -7.74871507811202e-19,
        0.0035921280365724616, -3.90923225015485e-20,
        -0.0014558343870500075, -4.528021102697416e-20,
        0.0005900274408832999, -5.0907881059533396e-20,
        -0.00023912911212249058, -1.1938491442160294e-20,
    ];

    private static ReadOnlySpan<double> ZeroTail =>
    [
        9.691532755754035e-05, -3.927741240271311e-05, 1.590775186439605e-05, -6.360840639260085e-06, 2.1673633623487625e-06,
    ];

    private static ReadOnlySpan<double> Exceptions =>
    [
        0.2090839974007307, 0.2060895682174111, 6.938893903907228e-18,
        0.25045124584266104, 0.2453427932931634, -4.930380657631324e-32,
        0.2732616759729058, 0.2666572131426731, -2.465190328815662e-32,
        0.29014730604948313, 0.28227038751434835, 1.3877787807814457e-17,
        0.30366226016540027, 0.29466049539433053, -1.232595164407831e-32,
        0.31632581559201983, 0.3061809362935471, -2.7755575615628914e-17,
        0.461477120447514, 0.43128734008648434, 1.3877787807814457e-17,
        0.47467676321215935, 0.44197029676395017, -2.7755575615628914e-17,
        0.503783454716579, 0.4650874392328906, -4.930380657631324e-32,
        0.5312951816943817, 0.4863705116640336, -2.7755575615628914e-17,
        0.6013177353473791, 0.5379865745157587, 2.7755575615628914e-17,
        0.6444266668744435, 0.5679060815628252, -4.930380657631324e-32,
    ];

    private static ReadOnlySpan<double> SmallCoefficients =>
    [
        -0.3333333333333333, 0.13333333333332006, -0.053968253965448285, 0.021869488267393555,
        -0.008863221769815069, 0.003591725367929998, -0.001449063961717272, 0.0005287354884097332,
    ];
}
