# How to Scale Your Model

## Part 1  

Algorithms are bounded by three things:

1. How fast our computer can do math (ops/second)
2. The bandwidth available for moving data (bytes/second)
3. Total memory available to store data (bytes)

---

## Computation

A deep learning model is effectively a bunch of matrix multiplications, each composed of floating point multiply and add ops.

$$
T_{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}}
$$

An NVIDIA H100 can perform `9.89e14` bfloat16 FLOPs/s. That means doing `1e12` FLOPs on an H100 will take roughly:

$$
\frac{1e12}{9.89e14} = 1.01\ \text{ms}
$$

---

## Communication

Within an accelerator, tensors need to be transferred between accelerator memory (HBM) and the compute cores. The bandwidth of this link is referred to as **"HBM Bandwidth"**.

When we distribute a model across multiple accelerators, tensors are frequently transferred between them. There are a few options for this on our hardware, each with different bandwidths.

$$
T_{comms} = \frac{\text{Communication Bytes}}{\text{Network/Memory Bandwidth Bytes/s}}
$$

Communication within a single chip can be overlapped with communication between chips.

---

## Lower and Upper Bounds

We can lower-bound training and inference time by using the maximum of computation time and communication time. We can also upper-bound with their sum.

$$
T_{lower} = \max(T_{math}, T_{comms})
$$

$$
T_{upper} = T_{math} + T_{comms}
$$

- $T_{math} > T_{comms}$ → **compute bound** / arithmetic intensity
- $T_{comms} > T_{math}$ → **communication bound**, and at least some fraction of our FLOPs/s is wasted waiting for data to be passed around / operational intensity

$$
\boxed{\text{Arithmetic Intensity} = \frac{\text{Computation FLOPs}}{\text{Communication Bytes}}}
$$

When our arithmetic intensity is high, $T_{math}$ is large compared to $T_{comms}$, and we typically use most of the available FLOPs. When the opposite is true, we spend more time on communication.

$$
T_{math} > T_{comms}
\iff \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} > \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}}
$$

$$
\iff \frac{\text{Computation FLOPs}}{\text{Communication Bytes}} > \frac{\text{Accelerator FLOPs/s}}{\text{Bandwidth Bytes/s}}
$$

$$
\iff \text{Intensity(Computation)} > \text{Intensity(Accelerator)}
$$

---

## Dot Product

Dot product of two vectors in bfloat16 precision, `x * y`: `bf16[N], bf16[N] → bf16[1]`.

Load `x`, `y` from memory, each of which has `2 * N = 2N` bytes, perform `N` multiplications and `N-1` additions, and write `2` bytes back into HBM.

$$
\text{Intensity(dot product)} = \frac{\text{Total FLOPs}}{\text{Total Bytes}} = \frac{N + N - 1}{2N + 2N + 2}
$$

$$
= \frac{2N - 1}{4N + 2}
= \frac{2\left(N - \tfrac{1}{2}\right)}{2(2N + 1)}
= \frac{N - \tfrac{1}{2}}{2N + 1}
\simeq \frac{1}{2}
\quad \text{as } N \to \infty
$$

So the dot product has an arithmetic intensity of $\frac{1}{2}$. The dot product does 0.5 floating point operations per byte loaded. This means our arithmetic intensity is lower than that of our hardware, and we will be **communication bound**.

---

## Matrix Multiplication

$$
X * Y \to Z
$$

- `X → bf16[B, D]`
- `Y → bf16[D, F]`
- `Z → bf16[B, F]`

To do the matmul we need to shift `2DF + 2BD` bytes, perform `2BDF` FLOPs, and write back `2BF`.

$$
\text{Intensity(matmul)} = \frac{2BDF}{2BD + 2DF + 2BF}
= \frac{BDF}{BD + DF + BF} \quad \text{(1)}
$$

If we assume our batch size `B` is small relative to `D` and `F`, then we can get:

$$
\frac{BDF}{BD + DF + BF} \approx \frac{BDF}{DF} = B > \frac{1.97e14}{8.20e11}
$$

$$
\boxed{B > 240}
$$

For a bfloat16 matmul to be compute bound on most TPUs, we need our batch size to be **greater than 240 (tokens)**.

> `1.97e14` FLOPs/s and `8.20e11` bytes/s are the TPU v5e peak compute and HBM bandwidth.

---

## Network

- `X ~ bf16[B, D]`
- `Y ~ bf16[D, F]`

$$
T_{math} = \frac{2BDF}{1.97e14}
$$

$$
T_{comms} = \frac{2BF}{4.5e10}
$$

$$
\text{Intensity} = \frac{2BDF}{2BF} = \frac{D}{2} > \frac{1.97e14}{4.5e10}
$$

$$
\boxed{D > 8755}
$$

Now it is all dependent on `D`.
---

## Questions

### Q1: Int8 Matmul

`int8` → 1 byte per element.

`X[B, D] * Y[D, F] → Z[B, F]`

1. How many bytes need to be loaded from memory? How many need to be written back to memory?
2. How many total ops?
3. What is the arithmetic intensity?
4. Roofline estimate for $T_{math}$ and $T_{comms}$. What are reasonable upper and lower bounds for the runtime of the whole operation?

### A1

**1. Bytes**

Since `int8` is 1 byte per element, we load `BD + DF` bytes and write back `BF` bytes.

**2. Total ops**

For a matmul, for a single output element there are `D` multiplications and `D - 1` additions, so per element:

$$
\approx 2D \ \text{FLOPs}
$$

The output has `B × F` elements, so:

$$
\text{Total FLOPs} = 2BDF
$$

**3. Arithmetic intensity**

$$
\text{Arithmetic Intensity} = \frac{\text{Total FLOPs}}{\text{Communication Bytes}} = \frac{2BDF}{BD + DF + BF}
$$

If `B` is small (`B << D, F`):

$$
\approx \frac{2BDF}{DF} = 2B
$$

For the matmul to be compute bound:

$$
2B > \frac{3.94e14}{8.2e11}
\;\Rightarrow\;
B > \frac{3.94e14}{8.2e11 \times 2}
\;\Rightarrow\;
\boxed{B > 240.24}
$$

> `3.94e14` FLOPs/s is the TPU v5e peak int8 compute and `8.2e11` bytes/s is its HBM bandwidth.

**4. Roofline estimate**

$$
T_{math} = \frac{2BDF}{3.94e14}
$$

$$
T_{comms} = \frac{BD + DF + BF}{8.2e11}
$$

So the lower bound is:

$$
T_{lower} = \max(T_{math}, T_{comms})
$$

and the upper bound is:

$$
\boxed{T_{upper} = T_{math} + T_{comms}}
$$

---

## Reference

- Austin et al., **"How to Scale Your Model"**, Google DeepMind, 2025.
  - Part 1: [All About Rooflines](https://jax-ml.github.io/scaling-book/roofline)
  - Full book: [jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book/)
