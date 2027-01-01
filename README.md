# CSharp2CUDA.Functions

CUDA's device functions, types and threads in C#. A kernel runs on the processor, with a real thread for each thread of a block, so you can set a breakpoint in it, test it and run it in CI on a machine without a graphics card.

It's for C# developers who know CUDA code, port it or check it. The functions keep CUDA's own names: `__popc`, `atomicAdd`, `__shfl_down_sync`, `sinpif`.

## Install

```shell
dotnet add package Supprocom.CSharp2CUDA.Functions
```

It needs .NET 10. No CUDA installation, no driver and no graphics card.

## Example

Two blocks of four threads. Each thread squares one value, and the first thread of each block adds them up.

```csharp
using Supprocom.CSharp2CUDA.Functions;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
using static Supprocom.CSharp2CUDA.Functions.CudaFloat;

float[] values = [1, 2, 3, 4, 5, 6, 7, 8];
float[] sums = new float[2];

launch(new dim3(2), new dim3(4), () =>
{
    var squares = sharedArray<float>("squares", 4);     // __shared__ float squares[4];
    var i = (int)threadIdx.x;
    var value = values[(blockIdx.x * blockDim.x) + i];
    squares[i] = value * value;

    __syncthreads();

    if (i == 0)
    {
        sums[blockIdx.x] = squares[0] + squares[1] + squares[2] + squares[3];
    }
});

Console.WriteLine($"{sums[0]} {sums[1]}");          // 30 174
Console.WriteLine($"{sqrtf(16)} {__popc(255)}");    // 4 8
```

If every thread of a block waits and none can go on, the launch ends with an exception that names the calls they wait in.

## What's in it

| Group | Examples |
|---|---|
| Integers and bits | `__clz`, `__popc`, `__brev`, `__byte_perm`, `__mulhi`, `__funnelshift_l`, `__viaddmax_s32` |
| Conversions | `__float2int_rn`, `__double2hiint`, `__float_as_int` |
| Atomics | `atomicAdd`, `atomicCAS`, `atomicInc`, with their `_block` and `_system` forms |
| Arithmetic with a rounding direction | `__dadd_ru`, `__fmaf_rz`, `__fdiv_rd` |
| Math, `double` and `float` | `sqrt`, `fma`, `exp`, `pow`, `sin`, `erfinv`, `tgamma`, `normcdf`, `cyl_bessel_i0`, `rsqrtf` |
| Types | `float4`, `make_int2`, `dim3`, with CUDA's size and alignment |
| Threads | `threadIdx`, `__syncthreads`, shared memory, `__shfl_sync`, `__ballot_sync`, `__match_all_sync`, `__reduce_add_sync` |
| Loads, stores and atomics with a cache hint or scope | `__ldg`, `__ldcg`, `__stcg`, `__nv_atomic_add` |
| Small and large number formats | `__half2float`, `__hadd`, `__float2bfloat16`, `Fp8E4M3`, `__float128` |
| Complex numbers | `cuCadd`, `cuCaddf`, `CudaComplexFloat`, `conj`, `polar` |
| Textures and surfaces | `tex2D`, `tex2DLod`, `surf2Dwrite` |
| Clusters, groups and matrix tiles | `this_cluster`, `this_grid`, `tiled_partition`, `wmma.mma_sync` |
| Calls from inside a kernel | `printf`, `assert`, `__trap`, `malloc`, `cudaLaunchDevice` |
| Barriers, pipelines and tensor copies | `CudaBarrier`, `CudaPipeline`, `__mbarrier_try_wait`, `cuTensorMapEncodeTiled` |

Every function's comment says what it returns and which document or source it follows.

## CUDA's type names

C# can't export type aliases from a library. To use CUDA's names, add the lines you need:

```csharp
global using cuComplex = Supprocom.CSharp2CUDA.Functions.float2;
global using cuFloatComplex = Supprocom.CSharp2CUDA.Functions.float2;
global using cuDoubleComplex = Supprocom.CSharp2CUDA.Functions.double2;
global using __half = System.Half;
global using __half2 = Supprocom.CSharp2CUDA.Functions.Half2;
global using __nv_bfloat16 = Supprocom.CSharp2CUDA.Functions.BFloat16;
global using __nv_bfloat162 = Supprocom.CSharp2CUDA.Functions.BFloat16x2;
```

Casts to and from `Half` follow .NET's rules. For CUDA's conversions, use functions such as `__half2int_rz` and `__float2half_rn`.

## Exact, or within CUDA's documented error

Integer and bit functions, conversions, atomics, arithmetic with a rounding direction, and functions such as `sqrt`, `fma`, `fmod` and `floor` are exact: they return the result that CUDA's documentation or the IEEE 754 standard defines. For functions such as `exp`, `sin` and `pow`, CUDA's documentation gives a largest error instead of an exact result. These return a value within that error, for most of them the correctly rounded one, so the last digits can differ from a graphics card's. The comment on each function says how exact it is, also for the few, such as `__powf`, for which CUDA documents no error. The math functions use only integer operations and operations that IEEE 754 defines exactly, so the same input gives the same number on every operating system and processor.

## Denormal numbers

CUDA's compiler option `-ftz` decides whether very small `float` values become zero. Pick the class that matches your build, once for the project:

```csharp
global using static Supprocom.CSharp2CUDA.Functions.CudaFloat;      // -ftz=false, CUDA's default
global using static Supprocom.CSharp2CUDA.Functions.CudaFloatFtz;   // -ftz=true
```

Use one of the two lines, not both. Arithmetic that has to flush goes through functions such as `__fadd_rn`, because C#'s own `+` keeps small values.

## Where the results come from

[RESEARCH-DISCLOSURE.md](https://github.com/Supprocom/CSharp2CUDA.Functions/blob/main/RESEARCH-DISCLOSURE.md) names the source of every function: NVIDIA's public documentation, the IEEE 754 standard, the NIST Digital Library of Mathematical Functions and CORE-MATH. No reverse engineering of CUDA against its license terms was done at any point.

CUDA is a trademark of NVIDIA Corporation. This project isn't affiliated with NVIDIA.

## Commercial license

You can already use and fork everything for free under the AGPL-3.0.
The Supprocom Commercial License: use every Supprocom .NET library in closed-source products, while your subscription is ongoing.
Tiers, prices and checkout: https://supprocom.mkn8rn.com/

## License

CSharp2CUDA.Functions is available under your choice of the [Supprocom Commercial License 4.1](https://github.com/Supprocom/CSharp2CUDA.Functions/blob/main/COMMERCIAL-LICENSE) or the [AGPL-3.0-only](https://github.com/Supprocom/CSharp2CUDA.Functions/blob/main/LICENSE). [THIRD-PARTY-NOTICES.txt](https://github.com/Supprocom/CSharp2CUDA.Functions/blob/main/THIRD-PARTY-NOTICES.txt) holds the notices of CORE-MATH, whose MIT-licensed code is part of this library.
