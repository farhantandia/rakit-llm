# Module 0 · GPU and measuring tools

**Position in the lab track:** Module 0 is the starting point for all Rakit LLM labs. Before building a tokenizer ([Module 1](modul1.md)) or training a mini GPT ([Module 2A](modul2a.md)), we must make sure our GPU timing, memory, and reproducibility tools measure accurately.

Every module in this lab compares two methods fairly: two tokenizers, two position schemes, or two kinds of attention. Such a comparison only holds if the measurement is accurate and consistent. Before touching any model, we must answer three questions with reliable numbers: how long an operation runs on the GPU (*Graphics Processing Unit*), how much GPU memory it uses, and whether results stay identical when repeated.

For example, multiplying two 4,096 × 4,096 matrices on our laptop GPU measures 0.785 ms when timed the wrong way, and 27.201 ms when timed correctly (Measured). The gap is about 35 times. If the wrong number is used, every conclusion about speed in later modules is wrong too.

This is the first module, so there are no results from other modules yet. Every number on this page was measured on a laptop with an NVIDIA GeForce RTX 4050 Laptop GPU (6 GB). On another GPU the numbers differ, but the pattern holds. The results of this module are reused by [Module 1](modul1.md) onwards: the functions `bench`, `mem_mb`, `peak_mb`, `set_seed`, and `log_result`, plus the GPU speed reference of 21.2 TFLOPS in bf16.

```mermaid
flowchart LR
  M0[Module 0<br/>measuring tools] --> M1[Module 1<br/>tokenizer] --> M2[Module 2<br/>GPT & position] --> M3[Module 3<br/>attention]
  style M0 fill:#3f51b5,color:#fff
```

## Goals

After this module, we can:

1. Time a GPU operation correctly, and explain why `time.perf_counter()` alone gives a wrong number.
2. Compute GPU speed in TFLOPS from a measured time.
3. Explain the difference between the number formats fp32, tf32, bf16, and fp16, with their pros and cons.
4. Measure the GPU memory currently in use and the peak memory of an operation.
5. Make experiments repeatable with a seed, and judge how much random factors affect a result.
6. Record every experiment result in a CSV file so all results can be compared in one table.

## Why it matters

There are three measurement mistakes that happen often. All of them are covered in this module:

| Mistake | Consequence | Covered in |
|---|---|---|
| Timing the GPU without waiting for it to finish | the time looks tens of times faster than reality | Step 2 |
| Looking only at memory after the operation finishes | the program runs out of memory even though the final number is small | Step 5 |
| Drawing a conclusion from a single run | a difference caused by randomness is taken as a difference caused by the method | Step 6 |

The choice of number format also affects real models directly. The weights of open models such as Llama 3 and Qwen3 are shared in bf16, which uses 2 bytes per parameter. A 1 billion parameter model needs 4 GB in fp32 and 2 GB in bf16 (Formula). On a 6 GB GPU, that gap decides which models can run at all.

## Prerequisites

- **Knowledge:** basic Python and a little PyTorch, that is, creating tensors and using the `@` operator for matrix multiplication. No GPU knowledge is needed; every term is explained in the glossary.
- **Earlier modules:** none. This is the first module.
- **To run the notebook:** one NVIDIA GPU with CUDA support, and the packages `torch` (CUDA build), `numpy`, `pandas`, `matplotlib`. No dataset is needed. Details are in the [Download](#download) section.

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | Does PyTorch see the GPU? | yes: RTX 4050 Laptop, 6.00 GiB, PyTorch 2.14.0 with CUDA 13.0 |
| 2 | Why is a plain timer wrong for the GPU? | without synchronize it measures 0.785 ms, with synchronize 27.201 ms |
| 3 | How do we time the GPU correctly? | the `bench` function: warmup 3 times, then the median of 10 runs |
| 4 | How do fp32, tf32, bf16, and fp16 differ? | bf16 21.2 TFLOPS, fp32 5.6 TFLOPS; but in bf16, 1 + 0.001 = 1 |
| 5 | How much memory does an operation use? | peak memory rises 128.0 MB while final usage rises 0.0 MB |
| 6 | How do we make results repeatable? | the same seed gives identical numbers; different seeds make the loss differ by up to 2.3 times |
| 7 | How do we record every result? | `log_result` writes one row per experiment to `results/modul0.csv` |

Every number on this page carries the label **Measured**, **Formula**, **Estimate**, or **Literature**. Their meaning is explained on the [home page](../index.md).

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| GPU (Graphics Processing Unit) | A processor with thousands of small cores that do many simple calculations at the same time. Well suited to matrix multiplication. | RTX 4050 Laptop |
| CPU (Central Processing Unit) | The computer's main processor. In this lab the CPU runs Python and sends commands to the GPU. | |
| CUDA | NVIDIA's platform for running programs on the GPU. PyTorch uses it under the hood. | `device="cuda"` |
| VRAM | The GPU's own memory, separate from the computer's RAM. Tensors computed on the GPU must live here. | 6 GB |
| Tensor | A collection of numbers shaped as a table with one, two, or more dimensions. The unit of data in PyTorch. | a 4,096 × 4,096 table of random numbers |
| Matmul (matrix multiplication) | Multiplying matrices, the main operation in neural networks. | `x @ x` |
| Kernel | One small program that runs on the GPU, for example one matmul. | |
| cuBLAS | NVIDIA's library of optimized matmul kernels. PyTorch uses it for the `@` operator. | |
| Asynchronous | The CPU sends a command to the GPU and moves straight to the next line without waiting for the result. | Step 2 |
| Synchronize | Make the CPU wait until every command on the GPU has finished. | `torch.cuda.synchronize()` |
| Warmup | Run an operation a few times before measuring, so one-time setup costs at the start are not measured. | 3 times in `bench` |
| Benchmark | A speed measurement done in a fixed way so results can be compared. | |
| Median | The middle value after sorting. Not affected by one or two extreme values. | the median of 1, 2, 3, 4, 100 is 3 |
| Outlier | A value far from most others, for example one run disturbed by another process. | |
| FLOP (floating point operation) | One arithmetic operation on a decimal number: one addition or one multiplication. | |
| TFLOPS | Tera-FLOP per second, that is 10¹² FLOP per second. A unit of compute speed. | 21.2 TFLOPS in bf16 |
| Floating point | How a computer stores decimal numbers, similar to scientific notation 1.2345 × 10³. | |
| Exponent | The part of a floating point number that sets the range: how large or small a number can be stored. | the power 10³ |
| Mantissa | The part of a floating point number that sets the precision: how many digits are kept. | 1.2345 |
| fp32, fp16, bf16 | Floating point formats of 32 bits, 16 bits, and 16 bits in the *brain float* variant that Google designed for deep learning. | Step 4 |
| tf32 (TensorFloat-32) | A compute mode for fp32 matmul on Tensor Cores: data is still stored in 32 bits, but precision inside the multiplication is reduced to make it faster. | Step 4 |
| Tensor Core | Special units in NVIDIA GPUs that compute low-precision matmul (tf32, bf16, fp16) much faster than regular cores. | |
| eps (machine epsilon) | The gap between 1 and the smallest number above 1 that a format can store. The smaller, the more precise. | bf16: 0.0078 |
| Mixed precision | A training technique: heavy computation runs in bf16 for speed, while the master weights are stored in fp32 so small changes are not lost. | Step 4 |
| Allocated memory | GPU memory currently used by tensors. | `torch.cuda.memory_allocated()` |
| Reserved memory | GPU memory PyTorch has already reserved, including parts that are currently empty. Always equal to or larger than allocated. | `torch.cuda.memory_reserved()` |
| Peak memory | The highest memory use while an operation runs. | `torch.cuda.max_memory_allocated()` |
| CUDA out of memory (OOM) | The error raised when a program asks for more GPU memory than is available. | |
| CUDA context | Memory used by the driver and CUDA itself. PyTorch does not count it, but `nvidia-smi` shows it. | |
| Intermediate result | A temporary tensor created in the middle of a calculation and then thrown away. | the result of `a @ a` before `.relu()` |
| Activation | The intermediate result of each neural network layer. During training, activations are kept to compute gradients. | |
| Forward pass, backward pass | Forward: compute the model's guess from the input. Backward: compute the gradient of the loss with respect to every weight. | |
| Loss | A number that measures how wrong the model's guess is. The smaller, the better. | 0.00324 in Step 6 |
| Gradient | For each weight: the direction and size of the change that lowers the loss. | |
| Optimizer, AdamW | An optimizer is the algorithm that changes weights based on gradients. AdamW is the optimizer most often used for LLMs. | |
| Learning rate | How big each weight update is. | `lr=1e-2` in Step 6 |
| Step | One weight update during training: compute the loss, compute gradients, change the weights. | 200 steps in Step 6 |
| Seed | The starting number of a random number generator. The same seed produces the same sequence of random numbers. | `set_seed(42)` |
| Pseudo-random | A sequence that looks random but is fully determined by the seed. | |
| CSV (comma-separated values) | A text table file: one row per record, columns separated by commas. Opens in Excel or pandas. | `results/modul0.csv` |

## Step 1: checking the GPU

Before measuring anything, we make sure PyTorch can use the GPU. The first notebook cell prints the location of the Python program, the PyTorch version, the CUDA version PyTorch was built with, whether a GPU is available, and the GPU name and total memory.

??? example "Code for step 1: checking the GPU and PyTorch version"

    ```python
    import sys, torch
    print(sys.executable)
    print(torch.__version__, "| CUDA build:", torch.version.cuda)
    print("GPU tersedia:", torch.cuda.is_available())
    props = torch.cuda.get_device_properties(0)
    print(props.name, f"{props.total_memory / 2**30:.2f} GiB")
    ```

**Result (Measured):** PyTorch 2.14.0 with CUDA 13.0, `GPU tersedia: True` ("GPU available"), and an NVIDIA GeForce RTX 4050 Laptop GPU with 6.00 GiB of memory (1 GiB = 2³⁰ bytes).

**How to read the result:** if the third line prints `GPU tersedia: False`, PyTorch does not see the GPU. The two most common causes: the installed PyTorch package is a build without CUDA, or the NVIDIA driver is not installed. Every later cell needs the GPU, so this has to be fixed first.

## Step 2: why a plain timer is wrong for the GPU

When Python runs `y = x @ x` with tensors on the GPU, the CPU does not do the multiplication itself. The CPU only sends a command to the GPU queue and moves straight to the next line. This way of working is called **asynchronous**. The benefit is that the CPU can prepare the next command while the GPU is still computing. The consequence for measurement: if the clock is read right after the `x @ x` line, we only measure the time the CPU took to send the command.

```mermaid
sequenceDiagram
  participant P as Python
  participant G as GPU
  P->>G: send matmul to the queue
  Note over P: perf_counter() stops here<br/>without sync
  G-->>G: computes ±27 ms
  P->>G: torch.cuda.synchronize()
  G-->>P: done
  Note over P: only now is the time correct
```

<div class="viz" data-viz="async"></div>

**Experiment:** the notebook creates a 4,096 × 4,096 tensor `x` of random fp32 numbers, then times `x @ x` with `time.perf_counter()` twice. Trial A reads the end time right after `x @ x`. Trial B calls `torch.cuda.synchronize()` first, so the CPU waits for the GPU to finish before reading the end time. The tensor and the operation are the same in both trials.

??? example "Code for step 2: trial A, without synchronize"

    ```python
    import time
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()          # pastikan pembuatan x sudah selesai

    t0 = time.perf_counter()
    y = x @ x
    t1 = time.perf_counter()
    print(f"tanpa sync : {(t1 - t0) * 1000:.3f} ms")
    ```

??? example "Code for step 2: trial B, with synchronize"

    ```python
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = x @ x
    torch.cuda.synchronize()          # tunggu GPU benar-benar selesai
    t1 = time.perf_counter()
    print(f"dengan sync: {(t1 - t0) * 1000:.3f} ms")
    ```

**Result (Measured):**

| Trial | Measured time | What was actually measured |
|---|---|---|
| A, without synchronize | 0.785 ms | the time the CPU took to send the command to the GPU queue |
| B, with synchronize | 27.201 ms | the time the GPU took to compute the matmul |

**From time to speed (Formula).** Multiplying two N × N matrices takes about N³ multiplications and N³ additions, so about 2 × N³ FLOP. For N = 4,096:

$$2 \times 4{,}096^3 = 137{,}438{,}953{,}472 \text{ FLOP} \approx 1.37 \times 10^{11} \text{ FLOP}$$

Divided by the time of trial B: 1.37 × 10¹¹ FLOP / 0.0272 seconds ≈ 5.1 × 10¹² FLOP per second, that is 5.1 TFLOPS. Divided by the time of trial A, the result is about 175 TFLOPS, an impossible number for this laptop GPU.

**How to read the result:** A is about 35 times smaller than B (27.201 / 0.785). If a benchmark reports a speed far above what the GPU can do, the most likely cause is timing without synchronize. Every GPU time measurement must end with `torch.cuda.synchronize()`.

!!! warning "Common pitfall"
    On the first run after opening the notebook, trial A can reach about 100 ms (Measured), because PyTorch sets up cuBLAS once at the start. That is a setup cost, not compute time. Without warmup, this cost ends up in the result.

## Step 3: the `bench` function for timing

Every time number in this lab is measured with the same function, `bench(fn, warmup=3, iters=10)`. How it works:

1. Run `fn` 3 times without measuring (warmup), to throw away setup costs such as the cuBLAS setup from Step 2.
2. Call `torch.cuda.synchronize()` so the warmup work is finished before measuring starts.
3. Run `fn` 10 times. Each time, the end time is read after `torch.cuda.synchronize()`.
4. Sort those 10 times and return the median, in seconds.

`bench` uses the median rather than the mean because one run disturbed by another process on the laptop can pull the mean far up. Example (Formula): the median of 10, 11, 10, 12, 95 ms is 11 ms, while the mean is 27.6 ms.

??? example "Code for step 3: the bench function"

    ```python
    def bench(fn, warmup=3, iters=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times.sort()
        return times[len(times) // 2]   # median, tahan terhadap outlier
    ```

This step only defines the function, so there is no measured result. Its output appears in Step 4.

## Step 4: the number formats fp32, tf32, bf16, and fp16

A computer stores decimal numbers in **floating point** format, which resembles scientific notation 1.2345 × 10³. The bits of a number are split into three parts:

| Part | Role | In the example 1.2345 × 10³ |
|---|---|---|
| sign (1 bit) | positive or negative | + |
| exponent | range: how large or small a number can be stored | 10³ |
| mantissa | precision: how many digits are kept | 1.2345 |

![Bit layout of fp32, tf32, bf16, fp16](../assets/diagrams/format-bit.svg)

More bits give more precision, but use more memory and compute more slowly. Four formats are common in deep learning:

| Format | Total bits | Exponent bits | Mantissa bits | Precision | Largest number | Used for |
|---|---|---|---|---|---|---|
| fp32 (float32) | 32 | 8 | 23 | ±7 decimal digits | ±3.4 × 10³⁸ | PyTorch default; master weights during training |
| tf32 (TensorFloat-32) | 19, stored in 32 | 8 | 10 | ±3 digits | ±3.4 × 10³⁸ | compute mode for fp32 matmul on Tensor Cores, not a storage format |
| bf16 (bfloat16) | 16 | 8 | 7 | ±2–3 digits | ±3.4 × 10³⁸ | training and inference of modern LLMs |
| fp16 (float16) | 16 | 5 | 10 | ±3 digits | 65,504 | inference; training needs an extra technique called *loss scaling* |

bf16 and fp32 have exponents of the same size (8 bits), so their range is the same; bf16 only gives up precision. fp16 is slightly more precise than bf16, but its largest number is only 65,504. Larger values become infinity (`inf`) and break training. That is why modern LLMs are usually trained in bf16. For tf32, data is still stored in 32 bits in memory, and the mantissa is cut to 10 bits only inside the multiplication. This mode is turned on with `torch.set_float32_matmul_precision("high")` without changing any other code.

### 4a. Speed of each format

**Experiment:** the notebook creates a random matrix `a32` (fp32, 4,096 × 4,096) and its copy `a16` (bf16), then times the matmul with `bench` in three settings: pure fp32 (mode `"highest"`), fp32 with tf32 (mode `"high"`), and bf16. The matrix size and the timing method are the same. Speed is computed with the formula from Step 2: 2 × N³ / time.

??? example "Code for step 4a: speed of fp32, tf32, and bf16"

    ```python
    N = 4096
    flop = 2 * N**3
    a32 = torch.randn(N, N, device="cuda")
    a16 = a32.to(torch.bfloat16)

    torch.set_float32_matmul_precision("highest")
    t = bench(lambda: a32 @ a32); print(f"fp32       : {t*1000:6.2f} ms  {flop/t/1e12:5.1f} TFLOPS")

    torch.set_float32_matmul_precision("high")      # izinkan TF32 (Tensor Core)
    t = bench(lambda: a32 @ a32); print(f"tf32       : {t*1000:6.2f} ms  {flop/t/1e12:5.1f} TFLOPS")

    t = bench(lambda: a16 @ a16); print(f"bf16       : {t*1000:6.2f} ms  {flop/t/1e12:5.1f} TFLOPS")
    torch.set_float32_matmul_precision("highest")   # kembalikan default
    ```

**Result (Measured):**

| Format | Time | Speed | Compared with fp32 |
|---|---|---|---|
| fp32 | 24.41 ms | 5.6 TFLOPS | 1× |
| tf32 | 12.82 ms | 10.7 TFLOPS | 1.9× faster |
| bf16 | 6.49 ms | 21.2 TFLOPS | 3.8× faster |

![Matmul 4096 × 4096 on RTX 4050](../assets/charts/modul0_matmul.svg)

**How to read the result:**

- tf32 and bf16 are faster because both use Tensor Cores. bf16 also reads half as many bytes as fp32, since each number takes 2 bytes instead of 4 bytes.
- The fp32 speed here (5.6 TFLOPS) is slightly higher than in Step 2 (5.1 TFLOPS). Step 2 measured once without warmup, while `bench` takes the median of 10 runs after warmup. The `bench` number is the one we use.
- The 21.2 TFLOPS figure (bf16) is the speed reference for this GPU in later modules.

### 4b. Precision of each format

**Experiment:** for fp32, bf16, and fp16, the notebook stores the number 1/3, computes 1 + 0.001, then prints the eps and largest number of each format with `torch.finfo`.

??? example "Code for step 4b: precision of each format"

    ```python
    for dt in [torch.float32, torch.bfloat16, torch.float16]:
        sepertiga = torch.tensor(1/3, dtype=dt)
        satu_plus = torch.tensor(1.0, dtype=dt) + torch.tensor(0.001, dtype=dt)
        info = torch.finfo(dt)
        print(f"{str(dt):15} 1/3={sepertiga.item():.10f}  1+0.001={satu_plus.item():.6f}  "
              f"eps={info.eps:.1e}  maks={info.max:.1e}")
    ```

**Result (Measured):**

| Format | 1/3 stored as | Result of 1 + 0.001 | eps | Largest number |
|---|---|---|---|---|
| fp32 | 0.3333333433 | 1.001000 | 1.2 × 10⁻⁷ | 3.4 × 10³⁸ |
| bf16 | 0.3339843750 | **1.000000** | 7.8 × 10⁻³ | 3.4 × 10³⁸ |
| fp16 | 0.3332519531 | 1.000977 | 9.8 × 10⁻⁴ | 6.6 × 10⁴ |

**How to read the result:** the eps of bf16 is 0.0078. After 1.0000, the next number bf16 can store is 1.0078; nothing in between exists. The result 1.001 is closer to 1.0000, so it is rounded to 1.0000 and the added 0.001 is lost.

The consequence for training: every weight `w` is updated with `w = w - lr * grad`. The value `lr * grad` is often very small, for example 0.0001. If a weight of 1.0 is stored in bf16, the result 1.0 − 0.0001 is rounded back to 1.0. If this happens at every step, the weight never changes and the model does not learn. The usual fix is **mixed precision**: the matmuls in the forward pass and backward pass run in bf16 for speed, while the master weights and the values kept by the optimizer stay in fp32.

### 4c. How far bf16 matmul results are from fp32

**Experiment:** the notebook computes `a32 @ a32` (fp32) and `a16 @ a16` (bf16), then finds the largest difference among the 16,777,216 elements of the result.

??? example "Code for step 4c: largest bf16 difference from fp32"

    ```python
    (a32 @ a32 - (a16 @ a16).float()).abs().max()
    ```

**Result (Measured):** the largest difference is 1.2467.

**How to read the result:** this difference has to be compared with the size of the numbers. Each output element is the sum of 4,096 products of two random numbers, so its size is usually around √4,096 = 64 (Formula, for random numbers with mean 0 and standard deviation 1). A largest difference of 1.25 on numbers usually around 64 means about 2%. For neural networks an error this size is usually acceptable. For weight updates as in Step 4b, it is not.

There are three limits of bf16 to keep in mind:

1. **The almost 4× speedup only applies to large operations** such as a 4,096 × 4,096 matmul. For small operations, or operations other than matmul such as softmax and layer normalization, more time goes into sending commands and reading and writing memory. When training a whole model, the total speedup is usually below 4× (Estimate).
2. **It needs a GPU whose Tensor Cores support bf16**, that is NVIDIA Ampere (for example RTX 30xx and A100) or newer. The RTX 4050 belongs to the Ada generation and supports bf16. Older GPUs such as the T4 and V100 do not.
3. **bf16 uses half the memory of fp32.** A 1 billion parameter model needs 4 GB in fp32 (4 bytes per parameter) and 2 GB in bf16 (2 bytes per parameter) (Formula).

## Step 5: measuring GPU memory

The **CUDA out of memory** error appears when a program asks for more GPU memory than is available, even for a moment. So what matters is the highest use (peak memory) while the operation runs, not the use after it finishes. PyTorch provides three functions:

| Function | Meaning |
|---|---|
| `torch.cuda.memory_allocated()` | memory currently used by tensors |
| `torch.cuda.max_memory_allocated()` | the highest memory since `torch.cuda.reset_peak_memory_stats()` was last called |
| `torch.cuda.memory_reserved()` | memory PyTorch has reserved from the GPU, including parts that are currently empty |

The notebook wraps the first two into `mem_mb()` and `peak_mb()`, which return numbers in MB. In this module 1 MB = 2²⁰ bytes = 1,048,576 bytes, the same way PyTorch counts. The number in `nvidia-smi` (NVIDIA's GPU monitor) is larger than all three, because `nvidia-smi` also counts the CUDA context, about 300–500 MB (Estimate).

**Calculation before the experiment (Formula):** an fp32 tensor of 4,096 × 4,096 holds 16,777,216 numbers. Each fp32 number uses 4 bytes, so the total is 67,108,864 bytes = 64 MB.

**Experiment:** after deleting the tensors from Step 4 and clearing memory, the notebook creates a tensor `a` (fp32, 4,096 × 4,096), computes `b = a @ a`, then computes `s = (a @ a).relu().sum()`. The last calculation creates two intermediate results of 64 MB (the result of `a @ a`, then the result of `.relu()`), then `.sum()` adds everything into one number and both intermediates are thrown away. The peak memory record is reset before each measurement.

??? example "Code for step 5: mem_mb, peak_mb, and clearing memory"

    ```python
    import gc

    def mem_mb():  return torch.cuda.memory_allocated() / 2**20
    def peak_mb(): return torch.cuda.max_memory_allocated() / 2**20

    for name in ["x", "y", "a32", "a16", "ref", "out", "rel"]:
        globals().pop(name, None)            # hapus kalau ada
    gc.collect(); torch.cuda.empty_cache()
    print(f"allocated: {mem_mb():.1f} MB   reserved: {torch.cuda.memory_reserved()/2**20:.1f} MB")
    ```

??? example "Code for step 5: memory of one matmul"

    ```python
    torch.cuda.reset_peak_memory_stats()
    a = torch.randn(4096, 4096, device="cuda")      # fp32
    print(f"setelah a     : {mem_mb():7.1f} MB")
    b = a @ a
    print(f"setelah a @ a : {mem_mb():7.1f} MB")
    print(f"puncak        : {peak_mb():7.1f} MB")
    # del a, b
    # gc.collect(); torch.cuda.empty_cache()
    # print(f"{mem_mb():.1f} MB")
    ```

??? example "Code for step 5: peak memory of intermediate results"

    ```python
    torch.cuda.reset_peak_memory_stats()
    before = mem_mb()
    s = (a @ a).relu().sum()      # hasil antara dibuat lalu dibuang, yang tersisa hanya 1 angka
    print(f"sekarang naik : {mem_mb() - before:7.1f} MB")
    print(f"puncak naik   : {peak_mb() - before:7.1f} MB")
    ```

**Result (Measured):**

| Measurement point | Memory | Explanation |
|---|---|---|
| start, after clearing | 8.1 MB allocated, 22.0 MB reserved | small tensors PyTorch still uses |
| after creating `a` | 72.1 MB | 8.1 MB left at the start + 64 MB for `a` |
| after `b = a @ a` | 136.1 MB | plus 64 MB for the result `b` |
| peak during `b = a @ a` | 136.1 MB | same as final use, because there is no temporary tensor |
| `(a @ a).relu().sum()`: rise in final use | 0.0 MB | only the single number `s` remains |
| `(a @ a).relu().sum()`: rise in peak | 128.0 MB | two 64 MB intermediates existed at the same time |

**How to read the result:** the 72.1 and 136.1 MB figures match the 64 MB per tensor calculation. The last two rows show why the final number can mislead: final use does not change, but during the calculation memory rises by 128.0 MB. During training, each layer's activations are kept during the forward pass because they are needed to compute gradients in the backward pass. All of those activations are in memory at the same time, so the memory limit of training is set by the peak. The number to watch is `peak_mb()`.

**Rough rule for training memory (Formula).** Training with AdamW in fp32 needs about 16 bytes per parameter, not counting activations: weight 4 bytes, gradient 4 bytes, and two values AdamW keeps for each parameter, 4 bytes each.

| Model | Calculation | Result |
|---|---|---|
| 20 million parameters | 20,000,000 × 16 bytes = 320,000,000 bytes | ±305 MB |
| 1 billion parameters | 1,000,000,000 × 16 bytes = 16,000,000,000 bytes | ±14.9 GB, does not fit on a 6 GB GPU |

## Step 6: seeds and repeatable results

Training uses random numbers in several places: the initial model weights, the order of the data, and dropout (randomly switching off some neurons during training). Random numbers on a computer are actually **pseudo-random**: a sequence that looks random but is fully determined by one starting number, the **seed**. The same seed always gives the same sequence.

This lab has three sources of random numbers, and the function `set_seed(seed=42)` sets all three at once:

| Source | Function that sets the seed |
|---|---|
| Python's built-in `random` module | `random.seed(seed)` |
| `numpy` | `np.random.seed(seed)` |
| `torch` | `torch.manual_seed(seed)`, for the CPU and all GPUs at once |

### 6a. Testing `set_seed`

**Experiment:** the notebook creates 3 random numbers after `set_seed(42)`, repeats this after `set_seed(42)` again, then creates the next 3 random numbers without setting the seed again.

??? example "Code for step 6a: the set_seed function and its test"

    ```python
    import random
    import numpy as np

    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    set_seed(42); print(torch.randn(3, device="cuda"))
    set_seed(42); print(torch.randn(3, device="cuda"))
    print(torch.randn(3, device="cuda"))      # tanpa set_seed ulang
    ```

**Result (Measured):** the first and second rows are identical: 0.1940; 2.1614; −0.1721. The third row differs (0.1391; −0.1082; −0.7174), because the random number generator continues its sequence from where it stopped.

### 6b. How much does the seed affect a training result?

**Experiment:** the function `train_toy(seed)` trains a small neural network (16 inputs → 64 neurons → 1 output) for 200 steps with AdamW (learning rate 0.01), to predict the `sin` of the sum of 16 input numbers. The data is always created with seed 0, so it is exactly the same in every run. Only the initial weights use the `seed` argument. The function returns the final loss as *mean squared error*, the mean of the squared difference between the model's guess and the correct answer. The notebook runs seeds 1, 2, and 3, then repeats seed 1.

??? example "Code for step 6b: train_toy with three seeds"

    ```python
    def train_toy(seed, steps=200):
        set_seed(0)                                    # data selalu sama
        X = torch.randn(512, 16, device="cuda")
        Y = torch.sin(X.sum(1, keepdim=True))
        set_seed(seed)                                 # hanya inisialisasi model yang beda
        model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        for _ in range(steps):
            loss = torch.nn.functional.mse_loss(model(X), Y)
            opt.zero_grad(); loss.backward(); opt.step()
        return loss.item()

    for s in [1, 2, 3]:
        print(f"seed {s}: loss akhir {train_toy(s):.5f}")
    print(f"ulang seed 1: {train_toy(1):.5f}")
    ```

**Result (Measured):**

| Seed | Final loss |
|---|---|
| 1 | 0.00324 |
| 2 | 0.00213 |
| 3 | 0.00143 |
| 1, repeated | 0.00324 |

**How to read the result:** the model, the data, and the training method are identical, yet the loss for seed 1 is about 2.3 times the loss for seed 3 (0.00324 / 0.00143, Formula). Repeating seed 1 gives exactly the same number, so the difference between seeds comes purely from the initial weights. This is a toy model with a very small loss. Seed-to-seed variation in a language model can be smaller or larger, and has to be measured separately.

!!! warning "Common pitfall"
    Suppose method A gives a loss of 3.10 and method B gives 3.13, each from a single run. That 0.03 gap may come from the method, or from the seed. To conclude that A is better, run each method with 2–3 seeds. If the gap between the methods is smaller than the variation between seeds, the result counts as a tie. Later modules read small gaps with this rule.

## Step 7: recording results to CSV

Cell outputs disappear when a notebook is rerun, while files stay. So every experiment is recorded as one row in a CSV file with the function `log_result(row)`:

1. `row` is a dictionary of column names and values, for example `{"dtype": "fp32", "ms": 24.41}`.
2. The function adds a `waktu` ("time") column with the current date and time, so every row can be told apart.
3. If `results/modul0.csv` does not exist yet, the function creates the `results/` folder and writes the header row first.
4. The new row is written in mode `"a"` (append), that is added at the bottom without deleting the old content.

Every row in one CSV file must have the same columns. Experiments with different columns go to another file, for example `results/modul1.csv` for Module 1. Every chart on this site is drawn from lab CSV files like this one.

??? example "Code for step 7: the log_result function"

    ```python
    import csv, os, datetime

    LOG = "results/modul0.csv"

    def log_result(row, path=LOG):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:          # "a" = append, tambah di bawah
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru:
                w.writeheader()
            w.writerow(row)
    ```

**Experiment:** for fp32 and bf16, the notebook creates a random matrix `m` (4,096 × 4,096), resets the peak memory record, times `m @ m` with `bench`, then records the format, size, time, speed, and peak memory with `log_result`. The CSV file is then read back with pandas and drawn as a bar chart.

??? example "Code for step 7: recording fp32 and bf16 matmul to CSV"

    ```python
    N = 4096
    for nama, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        m = torch.randn(N, N, device="cuda", dtype=dt)
        torch.cuda.reset_peak_memory_stats()
        t = bench(lambda: m @ m)
        log_result({"eksperimen": "matmul", "dtype": nama, "N": N,
                    "ms": round(t * 1000, 2),
                    "tflops": round(2 * N**3 / t / 1e12, 1),
                    "peak_mb": round(peak_mb(), 1)})
        del m
    print("tercatat di", LOG)
    ```

??? example "Code for step 7: reading the CSV and drawing the chart"

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(LOG)
    display(df)

    df.groupby("dtype")[["tflops"]].mean().plot.bar(legend=False, ylabel="TFLOPS", title="Matmul 4096×4096", rot=0)
    plt.show()
    ```

**Result (Measured):**

| Format | Time | Speed | Peak memory |
|---|---|---|---|
| fp32 | 27.29 ms | 5.0 TFLOPS | 272.3 MB |
| bf16 | 6.82 ms | 20.2 TFLOPS | 208.3 MB |

**How to read the result:**

- The speeds differ slightly from Step 4a (5.6 and 21.2 TFLOPS), because these CSV rows were measured in another session. A laptop GPU adjusts its speed to temperature and power, so results between sessions can differ by a few percent. Numbers that will be compared should be measured in the same session.
- Peak memory includes every tensor that still exists, not only `m`. Tensors `a` and `b` from Step 5 still exist (2 × 64 MB), plus the 8.1 MB left at the start, so the starting point is 136.1 MB. For fp32, `m` and the result of `m @ m` are 64 MB each, so the peak is 136.1 + 128 = 264.1 MB (Formula). For bf16, both are 32 MB each, so the peak is 136.1 + 64 = 200.1 MB (Formula). Both measured numbers are about 8 MB above the calculation; that gap is probably workspace memory cuBLAS uses during the matmul (Estimate).
- If the recording cell is run once more, the table has four rows, because `log_result` adds rows without deleting the old ones. The `waktu` column shows which run produced which row.

## Summary

1. Timing the GPU without `torch.cuda.synchronize()` gives 0.785 ms for a matmul that actually takes 27.201 ms (Measured). The `bench` function always uses warmup, synchronize, and the median.
2. Matmul speed reference for 4,096 × 4,096 on the RTX 4050 Laptop: fp32 5.6; tf32 10.7; bf16 21.2 TFLOPS (Measured). Between sessions, the numbers can shift by a few percent (fp32 5.0 and bf16 20.2 TFLOPS in another session).
3. bf16 is almost 4 times faster than fp32 and uses half the memory, but small changes are lost: 1 + 0.001 = 1 because the eps of bf16 = 0.0078 (Measured). That is why master weights stay in fp32 (mixed precision).
4. Peak memory can be far above final use: it rises 128.0 MB while final use rises 0.0 MB (Measured). Out of memory is decided by the peak.
5. From the seed alone, the loss of the same small model differs by up to 2.3 times (Measured). Small gaps between methods need several seeds before drawing a conclusion.

Next, [Module 1](modul1.md) builds a tokenizer, the part that turns text into numbers before it enters the model, and measures it with these tools.

## Exercises

1. Why does `bench` use the median rather than the mean?
2. A matmul benchmark on a laptop GPU reports 175 TFLOPS. What is the likely mistake?
3. Why are modern LLMs trained in bf16 rather than fp16, when both are 16 bits?
4. Method A gives a loss of 3.10 and method B gives 3.13, each with one seed. Is A certainly better? What should we do?
5. If the tensor `a` in Step 5 were created in bf16, how many MB would it use?

<details>
<summary>Answer</summary>

1. One disturbed run, for example by another process, can pull the mean far up. The median does not change because of one or two extreme values.
2. The measurement most likely did not call `torch.cuda.synchronize()`, so it only measured the time to send the command to the GPU (Step 2).
3. bf16 has an 8-bit exponent like fp32, so its range is the same (up to ±3.4 × 10³⁸). fp16 only goes up to 65,504; values above it become infinity and break training.
4. Not certainly. In Step 6b, the seed alone made the loss differ by up to 2.3 times. Run each method with 2–3 seeds, then compare the gap between the methods with the variation between seeds.
5. 16,777,216 numbers × 2 bytes = 33,554,432 bytes = 32 MB (Formula), half of fp32.

</details>

## Further reading

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Appendix A, introduction to PyTorch, including training on the GPU | a compact PyTorch introduction written for people who are about to build an LLM |
| Eli Stevens, Luca Antiga, and Thomas Viehmann, *Deep Learning with PyTorch*, Manning, 2020 | Chapter 3, tensors: data types, storage, and moving tensors to the GPU | an orderly explanation of tensors from the ground up |
| Stas Bekman, *Machine Learning Engineering Open Book*, free at [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | the sections on accelerators (GPUs) and data types (fp32, bf16, fp16, mixed precision) | written from experience training large LLMs; very practical |
| PyTorch documentation, [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html) | the *Asynchronous execution* and *Memory management* sections | the official source for the asynchronous behaviour and memory functions used in this module |
| David Kirk, Wen-mei Hwu, and Izzat El Hajj, *Programming Massively Parallel Processors*, 4th edition, Morgan Kaufmann, 2022 | Chapters 1 and 2, how a GPU works | for readers who want to understand GPUs more deeply; more technical than the other readings here |
| Paulius Micikevicius et al., *Mixed Precision Training*, 2017, [arxiv.org/abs/1710.03740](https://arxiv.org/abs/1710.03740) | the whole paper | the original mixed precision recipe: master weights in fp32 and loss scaling for fp16 |
| Dhiraj Kalamkar et al., *A Study of BFLOAT16 for Deep Learning Training*, 2019, [arxiv.org/abs/1905.12322](https://arxiv.org/abs/1905.12322) | the whole paper | shows that training in bf16 can match fp32 without loss scaling |

## Download

- [Module 0 notebook (.ipynb)](../downloads/modul0.ipynb), in Indonesian, without outputs: run it yourself cell by cell from the top, then compare with the numbers on this page. Some cells use variables from earlier cells, so if the kernel restarts, start again from the first cell.
- Needs an NVIDIA GPU with CUDA. The bf16 part needs an Ampere or newer GPU (RTX 30xx, A100, RTX 40xx). The free Colab T4 does not handle bf16 well, so bf16 numbers there will differ.
- Packages: `torch` (CUDA build), `numpy`, `pandas`, `matplotlib`.
- This module needs no dataset and no files from other modules. The notebook writes `results/modul0.csv`. The next module uses [prepare_data.py](../downloads/prepare_data.py) to download the data.
- Run time on the RTX 4050 Laptop: under 5 minutes (Estimate); the slowest cells are the matmul benchmarks and `train_toy`.

Author: M Farhan Tandia · Licence CC BY 4.0
