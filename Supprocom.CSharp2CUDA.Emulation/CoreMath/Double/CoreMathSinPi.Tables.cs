/* Correctly-rounded sine of binary64 value for angles in half-revolutions

Copyright (c) 2023-2026 Alexei Sibidanov <sibid@uvic.ca>.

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
// Ported to C# from src/binary64/sinpi/sinpi.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Emulation.CoreMath.Double;

internal static partial class CoreMathSinPi
{
    // double c[]
    private static ReadOnlySpan<double> SmallPoly =>
    [
        -5.1677127800499685, 2.550164039866476, -0.5992645046958942, 0.08212311566377814,
    ];

    // double ch[][2]
    private static ReadOnlySpan<double> HeadPoly =>
    [
        -5.16771278004997, 2.266562282579082e-16,
        2.5501640398773455, -7.931006368576524e-17,
        -0.5992645293207921, 2.8451766035406595e-17,
        0.08214588661112822, 5.247027059043154e-18,
    ];

    // double cl[3]
    private static ReadOnlySpan<double> TailPoly =>
    [
        -0.007370430945706094, 0.0004663027978725982, -2.19114224108643e-05,
    ];

    // double db[]
    private static ReadOnlySpan<double> Exceptions =>
    [
        76.0, -0.28849506280820947, 0.11609885713620693, 7.703719777548943e-34,
        108.0, -0.3005787441008465, 0.16468573164521988, 1.5407439555097887e-33,
        490.0, -0.7697642518336352, 0.6824141018348256, -2.7755575615628914e-17,
        903.0, -0.4353644416455609, 0.9827618721621488, 2.7755575615628914e-17,
    ];
}
