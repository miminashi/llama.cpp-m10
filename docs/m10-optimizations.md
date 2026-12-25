# Optimizations for Tesla M10 (Maxwell)

English | [日本語](m10-optimizations.ja.md)

This fork makes llama.cpp faster on the Tesla M10 (Maxwell, compute capability 5.0). It does not send PRs to upstream.

## Results

Qwen3.6-35B-A3B (MoE, UD-Q4_K_XL), measured on the same server on 2026-12-25. Generation is tg128, prompt processing is pp512 (`llama-bench`).

| | Before (4 GPUs, layer split) | After (8 GPUs, tensor split) | Speedup |
|---|---:|---:|---:|
| Generation | 11.2 t/s | **41.4 t/s** | **3.7x** |
| Prompt processing | 84 t/s | **352 t/s** | **4.2x** |

The number of GPUs also went from 4 to 8. With 4 GPUs on both sides, generation goes from 11.2 to 36.9 t/s (3.3x) and prompt processing from 84 to 281 t/s (3.3x). The original code on 8 GPUs with tensor split (NCCL) gives 18.3 t/s for generation and 97 t/s for prompt processing. With 8 GPUs and tensor split on both sides, the speedup is 2.3x for generation and 3.6x for prompt processing.

### How the generation speed adds up

```text
Before              4 GPUs  11.2  ###########
+ kernels           4 GPUs  18.2  ##################               +62%
+ tensor split      4 GPUs  29.4  #############################    +61%
+ flat allreduce    4 GPUs  34.2  ##################################    +17%
+ expert split      4 GPUs  36.9  #####################################    +8%  (prompt processing +58%)
+ 8 GPUs            8 GPUs  41.4  #########################################    +12%
```

**Quality:** against layer split, the mean KL divergence of the output is 0.0026, the top-1 token matches 98.2% of the time, and the PPL ratio is 1.0005.

### Long context

Speed with 32k tokens already in the context. Both sides use 8 GPUs with tensor split, measured in 3 alternating rounds on 2026-12-25 and 26.

| | Attention not shared | Shared (`LLAMA_SPLIT_ATTN_REPLICAS=1`) | Speedup |
|---|---:|---:|---:|
| Generation | 33.8 t/s | **39.8 t/s** | **1.18x** |
| Prompt processing | 112 t/s | **229 t/s** | **2.04x** |

With an empty context, generation is about the same (41.8 -> 41.7 t/s). These runs use a different set of GPUs, so do not compare them directly with the table above. The K/V copies need more memory: with a 128k context, each GPU uses 4.4 GB instead of 3.4 GB.

## Why it was slow

| M10 limit | Effect | Remedy |
|---|---|---|
| No int8 dot product instruction (dp4a) | Dot products are computed byte by byte, so the memory bandwidth is not fully used | Convert the weights to fp32 in registers and compute there |
| Each GPU is small (5 SMs, about 76 GB/s measured) | One GPU is slow | Tensor split: several GPUs compute each layer together |
| Kernel launches are expensive (about 2.7 us each) | After the split each computation is small, so the launch time stands out | Launch fewer kernels |
| No direct transfers between GPUs | Every reduction waits on a path through the host | A dedicated reduction kernel for small data |

## List of optimizations

Each gain comes from the A/B test of that change. The tests ran on different days and on different base code, so the gains do not multiply to the total. Unless noted, the gain is the generation speed of the 35B-A3B model. "#" is the number in the [log of measures](../experiments/m10/STATE.md) (Japanese).

### 1. Compute kernels

| # | Change | Gain | Main code |
|---|---|---|---|
| 0.5 | Port matrix multiplication and attention kernels that do not need dp4a ([credits](#credits)) | TinyLlama +62%, 35B prompt processing +19% | `mmv-nodp4a.cuh`, `mm-nodp4a.cuh`, `fattn-dec-nodp4a.cuh` |
| 1 | Tune the existing quantized matrix-vector path (MMVQ) for Maxwell | +29% | `mmvq.cu` |
| 16 | Use the fp32 kernels for the MoE experts too | +10.5% | `mmv-nodp4a.cuh` |
| 64 | Rewrite the Q4_K / Q5_K / Q6_K kernels to read 16 bytes at a time | +5 to 6% | `mmv-nodp4a.cuh` |
| 65 | Compute 2 to 4 tokens together (for MTP verification) | +4% with MTP | `mmv-nodp4a.cuh` |
| 62 | Skip the input quantization for Q8_0 | +3.6% | `mmv-nodp4a.cuh`, `mmvq.cu` |
| 69 | Read the router weights 16 bytes at a time | +1.6% (+4.1% with an F16 router model) | `mmv-nodp4a.cuh`, `mmvq.cu` |
| 66 | Long-context attention: run 2 blocks per SM | +11% at 16k, +22% at 32k | `fattn-dec-nodp4a.cuh`, `fattn.cu` |
| 5, 20 | Tune the settings for small token batches | Prompt processing of 2 to 8 tokens +13 to 28% | `mmvq.cu`, `ggml-cuda.cu` |

### 2. Fewer launches and less waiting

| # | Change | Gain | Main code |
|---|---|---|---|
| 2 | Enable CUDA graphs on Maxwell by default | +6% | `ggml-cuda.cu` |
| 36 | Issue work to all GPUs before the MoE host sync | Prompt processing +51 to 53% | `ggml-backend-meta.cpp` |
| 49, 68 | Merge matrix-vector products that share an input into one launch | +2.9% (1481 -> 1189 launches per token per GPU) | `fusion.cu`, `mmid.cu`, `qwen35moe.cpp` |

### 3. Sharing work between GPUs

| # | Change | Gain | Main code |
|---|---|---|---|
| 13, 28 | Use tensor split, with NCCL built for sm_50 | +61% (from the chart above) | No code change |
| 42 | Reduce small data (AllReduce) in one step with a kernel that uses host memory | +17% on 4 GPUs (from the chart above) | `allreduce.cu` |
| 46 | Assign whole MoE experts to GPUs | +8% on 8 GPUs, prompt processing +79% | `llama-model.cpp`, `ggml-backend-meta.cpp` |
| 67 | Split the shared expert between GPUs too | +5.4%, prompt processing +7.5% | `llama-model.cpp` |
| LC | Keep copies of the K/V heads on the idle GPUs and share the attention work between all GPUs | +18% with a 32k context, prompt processing +104% | `llama-model.cpp`, `ggml-backend-meta.cpp`, `fattn.cu`, `allreduce.cu` |

Files without a path are in `ggml/src/ggml-cuda/`. `ggml-backend-meta.cpp` is in `ggml/src/`, `llama-model.cpp` in `src/`, and `qwen35moe.cpp` in `src/models/`.

#### How LC works: sharing attention between all GPUs

This model has only 2 K/V heads. Tensor split assigns whole K/V heads to GPUs, so only 2 of the 8 GPUs computed each full-attention layer. Now 4 GPUs hold each K/V head, and every GPU does 1/8 of the work.

![Which GPUs compute attention](m10-images/fig1_placement_en.svg)

In **prompt processing**, most of the time goes to multiplying Q by K, so the GPUs share the Q heads. Each GPU writes zeros for the heads it does not compute. The AllReduce that was already there then sums the parts into the full result.

![Sharing the Q heads in prompt processing](m10-images/fig2_heads_en.svg)

In **generation**, most of the time goes to reading K/V from memory. Splitting the Q heads would not reduce the reads, so the GPUs share the K/V rows. The softmax needs the global maximum and denominator, so the GPUs exchange only these two values. This is used when the context is longer than about 4096 tokens.

![Sharing the K/V rows in generation](m10-images/fig3_rows_en.svg)

The formulas and the time breakdown are in the [long-context report](../report/2026-12-26_003211_m10_long_context.md) (Japanese).

## Tried but not adopted

| # | Change | Result |
|---|---|---|
| 3 | fp32 dot products in MMVQ for Q4_0 / Q8_0 | Slower (Q8_0 was later improved in a different way, see 62) |
| 6 | Fuse matrix-vector products with the operations that follow | 7% fewer launches, but generation about 1% slower |
| 7 | Enable the quantized batch path (MMQ) | +2.4% with tensor split, -4.5% with layer split |
| 11 | Change the column limit of the custom matrix multiplication | The current 256 is fine |
| 18 | Compute all experts in one launch | 2 to 8 times slower |
| 27 | Issue work from one thread per GPU | Generation 3 to 5% slower |
| 33 | Overlapped speculative decoding with a small model on another GPU | Slower than the main model alone |
| 41 | Upload inputs asynchronously | No difference |

## Usage

```bash
# build (build NCCL from source with NVCC_GENCODE=sm_50 first)
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=<nccl>/include -DNCCL_LIBRARY=<nccl>/lib/libnccl.so
cmake --build build -j 16

# run on 8 GPUs
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 NCCL_PROTO=LL
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./build/bin/llama-server -m <model.gguf> -ngl 99 -sm tensor -fa 1
```

| Environment variable | Meaning | Default |
|---|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | Use the dedicated kernel to reduce small data (3 or more GPUs) | NCCL |
| `LLAMA_SPLIT_EXPERTS=1` | Assign whole experts to GPUs | Off |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | Share the attention work between all GPUs when there are more GPUs than K/V heads (Qwen3.5 / 3.6, even tensor split, CUDA only). Does not work with imatrix | Off |
| `GGML_CUDA_NO_MMV_Q8_0=1` | Do not use the kernel from 62 (for comparison) | Used |
| `GGML_CUDA_NO_MMV_F=1` | Do not use the kernel from 69 (for comparison) | Used |

### What to choose

- **One user:** 8 GPUs + MTP (`--spec-type draft-mtp --spec-draft-n-max 2`, needs the MTP version of the model). The mean over 6 prompts is 46.1 t/s, against 41.1 t/s without MTP
- **Mostly Japanese text:** faster without MTP (41.3 t/s, against 36.5 t/s with MTP)
- **Two or more users at the same time:** two instances with 4 GPUs each, without MTP

Most measurements use Qwen3.6-35B-A3B. 46 and 67 only help MoE models. The effect on other GPUs has not been tested.

## More details (Japanese)

- [Final report](../report/2026-12-25_173146_m10_final_report.md): comparison with the original code, long run, how to reproduce
- [Long-context report](../report/2026-12-26_003211_m10_long_context.md): how attention is shared, and measurements
- [Log of measures](../experiments/m10/STATE.md): results and decisions for about 70 measures
- [Results of each measure](../experiments/m10/results/)
- [Measurements and research before the work](../report/2026-12-13_195652_m10_maxwell_baseline.md)

## Credits

0.5 is a port of the patch `02-cuda-nodp4a.patch` from [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT License). The kernels in 16, 64, 65, 62, 69 and 66 build on it.
