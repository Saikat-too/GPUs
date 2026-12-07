# GPUs

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![CUDA](https://img.shields.io/badge/CUDA-11%2B-green.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

My learning journey in **GPU programming**: writing CUDA kernels,understanding PyTorch internals, and math behind GPU performance.

Everything here is something I wrote or noted down myself while learning. I try to keep it as simple as possible. 


## What's inside

| Folder | What it is | Status |
|--------|------------|--------|
| [`pmpp/`](pmpp) | Notes and CUDA code from the book *Programming Massively Parallel Processors* | Chapters 1-4 and 6 done |
| [`leetGPU/`](leetGPU) | 20 CUDA kernels for common GPU problems | Ongoing |
| [`pytorch/`](pytorch) | PyTorch basics, neural network parts, and architectures | Done for now |
| [`perf-math/`](perf-math) | Math notes on GPU performance | More coming |

---

## pmpp

Notes and code following the book *Programming Massively Parallel Processors*.

| Chapter | What I covered | Code |
|---------|----------------|------|
| [Ch 1](pmpp/ch1) | Introduction: CPU vs GPU (latency vs throughput) | n/a |
| [Ch 2](pmpp/ch2) | Data parallelism, kernels, GPU memory, thread IDs | `vectorAdd.cu` |
| [Ch 3](pmpp/ch3) | 2D grids and blocks, row-major layout | `MatrixMultiplicationKernel.cu` |
| [Ch 4](pmpp/ch4) | GPU architecture, `__syncthreads()`, warps, divergence | `reverse.cu`, `warp_divergence.cu` |
| [Ch 6](pmpp/ch6_Performance_Consideration) | Memory coalescing, shared memory, thread coarsening | n/a |

## leetGPU

Small CUDA kernels for common GPU problems.

- **Math and arrays:** vector addition, matrix addition, matrix copy, matrix transpose, matrix multiplication, reverse array, interleave, 1D convolution, reduction
- **Activation functions:** ReLU, Leaky ReLU, Sigmoid, SiLU, GELU, Softmax, value clipping
- **Gated units:** Gaussian Error Gated Linear Unit, Swish Gated Linear Unit
- **Images:** color inversion, RGB to grayscale
- **Other:** Rainbow Table (hashing)

## pytorch

- **Basics** (`pytorch/basic`): tensor operations, broadcasting, indexing, autograd, in-place operations, memory layout
- **Neural network parts** (`pytorch/neural_net`): activations, losses, weight initialization, linear layer, MLP, custom dataset, training loop
- **Architectures** (`pytorch/architecture`): [Attention](pytorch/architecture/attention), [CNN](pytorch/architecture/cnn), [ResNet](pytorch/architecture/ResNet)

## perf-math

Notes on how fast GPU programs can run, using simple math.

| # | Note | Source |
|---|------|--------|
| 01 | [Rooflines](perf-math/01-rooflines.md) | How to Scale Your Model, Part 1 |

---

## Getting started

**PyTorch**

```bash
bash pytorch/setup_venv.sh
source pytorch/venv/bin/activate
```

Packages are listed in [`pytorch/requirements.txt`](pytorch/requirements.txt).

**CUDA**

You need an NVIDIA GPU and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Then compile and run any `.cu` file:

```bash
nvcc pmpp/ch2/vectorAdd.cu -o vectorAdd
./vectorAdd
```

## License

MIT. See [LICENSE](LICENSE).
