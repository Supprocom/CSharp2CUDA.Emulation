/* Correctly-rounded cosine of binary64 value for angles in half-revolutions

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
// Ported to C# from src/binary64/cospi/cospi.c at commit 441f0ee.

namespace Supprocom.CSharp2CUDA.Functions.CoreMath.Double;

internal static partial class CoreMathCosPi
{
    // double c[]
    private static ReadOnlySpan<double> SmallPoly =>
    [
        -4.934802200544677, 4.058712126397995, -1.3352627150260947, 0.2352676329578543,
    ];

    // double ch[][2]
    private static ReadOnlySpan<double> HeadPoly =>
    [
        -4.934802200544679, -3.1326477543698557e-16,
        4.0587121264167685, -2.6602001251237696e-16,
    ];

    // double cl[3]
    private static ReadOnlySpan<double> TailPoly =>
    [
        -1.3352627688545893, 0.23533062651336675,
    ];

    // double db[]
    private static ReadOnlySpan<double> Exceptions =>
    [
        903.0, -0.4353644416455609, 0.9827618721621488, 2.7755575615628914e-17,
        1029.0, -0.2054081486214514, 0.9999717823723789, 2.7755575615628914e-17,
        1078.0, 0.24797721050681787, 0.9965553908865775, 2.7755575615628914e-17,
        1217.0, 0.8765634981510289, 0.956297553094254, -2.7755575615628914e-17,
        1025.0, 0.4269653034352614, 0.9999982674855579, 2.7755575615628914e-17,
        1026.0, -0.46540800744392774, 0.9999963252468885, 2.7755575615628914e-17,
        1033.0, 0.9522633060310959, 0.9998943512484293, -2.7755575615628914e-17,
        1235.0, 0.48555020455694375, 0.9479560751507496, -2.7755575615628914e-17,
    ];
}
