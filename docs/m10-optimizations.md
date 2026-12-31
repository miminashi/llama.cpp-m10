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

Speed with 32k or 64k tokens already in the context. All columns use 8 GPUs with tensor split. Neighboring columns were measured against each other in 3 alternating rounds (2026-12-25 and 26).

| | Attention not shared | Shared (`LLAMA_SPLIT_ATTN_REPLICAS=1`) | Plus LP1 and LP2 |
|---|---:|---:|---:|
| 32k: prompt processing | 112 t/s | 229 t/s | **288 t/s** |
| 32k: generation | 33.8 t/s | 39.8 t/s | **40.4 t/s** |
| 64k: prompt processing | not measured | 160 t/s | **223 t/s** |
| 64k: generation | not measured | 37.2 t/s | **37.7 t/s** |

With an empty context, generation is about 42 t/s in all cases. These runs use a different set of GPUs, so do not compare them directly with the table above. The K/V copies need more memory: with a 128k context, each GPU uses 4.4 GB instead of 3.4 GB.

### Prompt processing (PP1 and PP2)

These values add PP1 and PP2 (`LLAMA_SPLIT_EXPERT_REPLICAS=1`) to the last column of the table above. 3 alternating rounds (2026-12-27).

| Context | Before PP1 and PP2 | After | Factor |
|---|---:|---:|---:|
| Empty | 409 t/s | **554 t/s** | 1.36x |
| 32k | 288 t/s | **353 t/s** | 1.22x |
| 64k | 223 t/s | **261 t/s** | 1.17x |

The generation speed does not change (99.6 to 100.4%). The KLD is 0.0028. With the copies of the experts and a 128k context, each GPU uses 6.4 GiB of VRAM instead of 4.4 GiB.

### Speed in real use (RU1 to RU6)

llama-server with MTP (K=2). "Before" is the state with PP2 and `-ub 512`, "after" adds RU1 to RU6 with `-ub 1344`. 3 alternating rounds (2026-12-27). The prompt columns are the mean speed over the whole 32k or 64k prompt.

| Context | Generation: before | After | Factor | Whole prompt: before | After | Factor |
|---|---:|---:|---:|---:|---:|---:|
| Empty | 45.7 t/s | **58.0 t/s** | 1.27x | - | - | - |
| 32k | 45.6 t/s | **52.7 t/s** | 1.15x | 388 t/s | **484 t/s** | 1.25x |
| 64k | 40.7 t/s | **47.1 t/s** | 1.16x | 322 t/s | **396 t/s** | 1.23x |

The KLD is 0.0030 with a context of 512 and 0.0014 with 8192. With a 128k context, each GPU uses 7.6 GiB of VRAM instead of 7.0 GiB, because of the larger `-ub`.

### Qwen4-35B-A3B (Q1 to Q9)

Qwen4-35B-A3B (UD-Q4_K_XL, built-in MTP) in llama-server with MTP (K=2). "Before" is the state with RU6 and `-ub 512`, "after" adds Q1 to Q9 with `-ub 1024`. 3 alternating rounds (2026-12-30 and 31).

| Context | Generation: before | After | Factor | Whole prompt: before | After | Factor |
|---|---:|---:|---:|---:|---:|---:|
| Empty | 29.2 t/s | **40.2 t/s** | 1.38x (note) | - | - | - |
| 32k | 21.7 t/s | **36.7 t/s** | 1.69x | 156 t/s | **247 t/s** | 1.58x |
| 64k | 19.1 t/s | **39.2 t/s** | 2.06x | 115 t/s | **233 t/s** | 2.03x |

Note: the first "before" round ran in a slow state. Without it the factor is 1.28x. The cause of the slow state is not known.

The KLD is 0.0177 with a context of 512 (before: 0.0175) and 0.0115 with 8192 (before: 0.0114). For Qwen4 a different `-ub` alone gives 0.0099, so do not compare these values with those of Qwen3.6. With a 128k context, each GPU uses 7.6 GiB of VRAM instead of 6.4 GiB. The speed of Qwen3.6 does not change (100.2 to 101.0%).

## Why it was slow

| M10 limit | Effect | Remedy |
|---|---|---|
| No int8 dot product instruction (dp4a) | Dot products are computed byte by byte, so the memory bandwidth is not fully used | Convert the weights to fp32 in registers and compute there |
| Each GPU is small (5 SMs, about 76 GB/s measured) | One GPU is slow | Tensor split: several GPUs compute each layer together |
| Kernel launches are expensive (about 2.7 us each) | After the split each computation is small, so the launch time stands out | Launch fewer kernels |
| No direct transfers between GPUs | Every reduction waits on a path through the host | A dedicated reduction kernel for small data |

## List of optimizations

Each gain comes from the A/B test of that change. The tests ran on different days and on different base code, so the gains do not multiply to the total. Unless noted, the gain is the generation speed of the 35B-A3B model. "#" is the number in the [log of measures](../experiments/m10/STATE.md) (Japanese). Select it to see a figure of how it works.

### 1. Compute kernels

| # | Change | Gain | Main code |
|---|---|---|---|
| [0.5](#fig-k1) | Port matrix multiplication and attention kernels that do not need dp4a ([credits](#credits)) | TinyLlama +62%, 35B prompt processing +19% | `mmv-nodp4a.cuh`, `mm-nodp4a.cuh`, `fattn-dec-nodp4a.cuh` |
| [1](#fig-k4) | Tune the existing quantized matrix-vector path (MMVQ) for Maxwell | +29% | `mmvq.cu` |
| [16](#fig-k1) | Use the fp32 kernels for the MoE experts too | +10.5% | `mmv-nodp4a.cuh` |
| [64](#fig-k1) | Rewrite the Q4_K / Q5_K / Q6_K kernels to read 16 bytes at a time | +5 to 6% | `mmv-nodp4a.cuh` |
| [65](#fig-k3) | Compute 2 to 4 tokens together (for MTP verification) | +4% with MTP | `mmv-nodp4a.cuh` |
| [62](#fig-k1) | Skip the input quantization for Q8_0 | +3.6% | `mmv-nodp4a.cuh`, `mmvq.cu` |
| [69](#fig-k2) | Read the router weights 16 bytes at a time | +1.6% (+4.1% with an F16 router model) | `mmv-nodp4a.cuh`, `mmvq.cu` |
| [66](#fig-k5) | Long-context attention: run 2 blocks per SM | +11% at 16k, +22% at 32k | `fattn-dec-nodp4a.cuh`, `fattn.cu` |
| [LP1](#fig-lp1) | Prompt processing with a long context: keep Q and the running sums of attention in registers | Kernel alone 1.85x. With LP2, prompt processing +26% at 32k and +40% at 64k | `fattn-pp-nodp4a.cuh`, `fattn.cu` |
| [PP1](#fig-pp1) | Prompt processing: compute all MoE experts (up, gate, down, weighted sum) in a few launches, with no CPU wait | Prompt processing +18% | `mmid-nodp4a.cu`, `fusion.cu` |
| [RU1](#fig-k3) | Extend the kernels from 62 and 68 to 2 to 4 tokens, and compute Q5_K experts in fp32 for several tokens too | Verification of 3 tokens 38.7 -> 36.3 ms, 1.2 ms more from Q5_K | `mmv-nodp4a.cuh`, `mmvq.cu` |
| [Q1](#fig-q1) | Sparse attention of Qwen4: Maxwell kernels that read only the selected K/V rows | Together with Q2, Q3 and Q8, generation at 32k 20.7 -> 29.5 t/s, prompt 154 -> 219 t/s (one run) | `fattn-dec-nodp4a.cuh`, `fattn-pp-nodp4a.cuh`, `fattn.cu` |
| Q3 | Read evenly spaced indexer keys in place, without a copy | See Q1 | `qwen4exp.cpp` |
| Q4 | Tune the Q6_K expert kernel and the Q8_0 products of the hyper-connections for short rows | Q6_K kernel alone 329 -> 125 us | `mmv-nodp4a.cuh` |
| Q5 | Score the indexer keys of a few tokens in one pass, and rank the picks of a row list only once | Generation at 32k +6.4%, 2% more from the ranks | `lightning-indexer-nodp4a.cuh`, `top-k-mask.cu` |
| [5, 20](#fig-k4) | Tune the settings for small token batches | Prompt processing of 2 to 8 tokens +13 to 28% | `mmvq.cu`, `ggml-cuda.cu` |

### 2. Fewer launches and less waiting

| # | Change | Gain | Main code |
|---|---|---|---|
| [2](#fig-l1) | Enable CUDA graphs on Maxwell by default | +6% | `ggml-cuda.cu` |
| [36](#fig-l2) | Issue work to all GPUs before the MoE host sync | Prompt processing +51 to 53% | `ggml-backend-meta.cpp` |
| [49, 68](#fig-l3) | Merge matrix-vector products that share an input into one launch | +2.9% (1481 -> 1189 launches per token per GPU) | `fusion.cu`, `mmid.cu`, `qwen35moe.cpp` |
| RU2 | When sampling, build only the candidates that top-k can keep (the vocabulary has about 250k tokens) | CPU time 0.72 -> 0.14 ms per call | `common/sampling.cpp` |
| [RU3](#fig-ru3) | Merge the MTP catch-up with the first step of the next draft | 2 MTP passes per round instead of 3 | `common/speculative.cpp` |
| [RU5](#fig-ru5) | While reading a prompt, the MTP block computes only K and V | Prompt processing +2.5% | `qwen35moe.cpp`, `llama-graph.cpp` |
| [Q7](#fig-q7) | Keep one graph of the MTP draft for each number of tokens and use it again | Generation with an empty context +10%, memory +8 MiB | `llama-context.cpp` |
| Q8 | For Qwen4 too, the MTP block computes only K and V while reading a prompt (as in RU5). Graphs are rebuilt every 1024 tokens of context instead of 256 | See Q1 (the rebuild part was not measured alone) | `qwen4exp.cpp`, `llama-kv-cache.cpp` |

### 3. Sharing work between GPUs

| # | Change | Gain | Main code |
|---|---|---|---|
| [13, 28](#fig-g1) | Use tensor split, with NCCL built for sm_50 | +61% (from the chart above) | No code change |
| [42](#fig-g2) | Reduce small data (AllReduce) in one step with a kernel that uses host memory | +17% on 4 GPUs (from the chart above) | `allreduce.cu` |
| [46](#fig-g3) | Assign whole MoE experts to GPUs | +8% on 8 GPUs, prompt processing +79% | `llama-model.cpp`, `ggml-backend-meta.cpp` |
| [67](#fig-g4) | Split the shared expert between GPUs too | +5.4%, prompt processing +7.5% | `llama-model.cpp` |
| [LC](#fig-lc) | Keep copies of the K/V heads on the idle GPUs and share the attention work between all GPUs | +18% with a 32k context, prompt processing +104% | `llama-model.cpp`, `ggml-backend-meta.cpp`, `fattn.cu`, `allreduce.cu` |
| [LP2](#fig-lp2) | Send the attention mask and the other inputs to all GPUs at the same time | Transfer 46.6 -> 10.1 ms at 32k, prompt processing +2% | `ggml-backend-meta.cpp`, `ggml-backend.cpp` |
| [PP2](#fig-pp2) | Keep a copy of the experts on the neighbour GPU and balance the load for each batch | Prompt processing +15% on top of PP1 | `llama-model.cpp`, `ggml-backend-meta.cpp`, `mmid-nodp4a.cu` |
| [RU4](#fig-ru4) | Two-phase flat AllReduce: a GPU reads about 2 tensors instead of 8 | Verification of 3 tokens 36.4 -> 34.3 ms | `allreduce.cu` |
| RU6 | Settings for prompt processing: `-ub 1344` and `NCCL_PROTO=Simple` (LL is for small transfers, which flat handles now) | about +8% from `-ub`, +10% from NCCL | No code change |
| [Q2](#fig-q2) | Extend the K/V copies of LC to Qwen4, and share the row lists between the GPUs | See Q1 | `llama-model.cpp`, `fattn.cu` |
| [Q6](#fig-q6) | Use the expert copies of PP2 in generation too, to balance the verification of a few tokens | Generation +1% | `mmid.cu`, `mmvq.cu` |
| Q9 | Setting for Qwen4: `-ub 1024`. 2048 does not fit in memory | Prompt +11% (32k) | No code change |

Files without a path are in `ggml/src/ggml-cuda/`. `ggml-backend-meta.cpp` is in `ggml/src/`, `llama-model.cpp` in `src/`, and `qwen35moe.cpp` in `src/models/`.

## How each one works

The numbers in parentheses are those of the tables above. The figures show the idea: the lengths of the bars are not measured times.

### How: 1. Compute kernels

<a id="fig-k1"></a>

#### Dot products in fp32 (0.5, 16, 62, 64)

Maxwell has no int8 dot product instruction, so the original kernels multiplied byte by byte. The new kernels turn the weights into fp32 in registers and use multiply-add, which the GPU does well. 16 extends this to the MoE experts, and 62 to Q8_0. 62 also removes the conversion of the input to integers, which cost about 250 launches per token per GPU. 64 replaces the type conversion instruction with the cheaper `byte_perm` (byte shuffle).

![Dot products in fp32 (0.5, 16, 62, 64)](m10-images/k1_fp32_en.svg)

<a id="fig-k2"></a>

#### Read 16 bytes at a time (64, 69)

The amount of data in flight is roughly the number of threads times the bytes per load. The figure shows F16 weights in 69. 64 does the same for Q6_K, whose blocks do not start at 16-byte boundaries.

![Read 16 bytes at a time (64, 69)](m10-images/k2_wide_load_en.svg)

<a id="fig-k3"></a>

#### Compute 2 to 4 tokens together (65)

MTP verifies its predictions 2 to 4 tokens at a time. The weights are converted only once, and the results are bit-identical to computing one token at a time. A Q4_K product (4096 x 14336) with 3 tokens goes from 1.35 ms to 0.84 ms.

![Compute 2 to 4 tokens together (65)](m10-images/k3_multi_token_en.svg)

<a id="fig-k4"></a>

#### Change the block shape (1, 20)

The arithmetic stays the same. Only the number of threads and rows per block changes. The figure shows the case of one token (1). 20 tunes the same settings for 2 to 8 tokens: for example, 1 warp x 4 rows for Q4_0 and Q8_0.

![Change the block shape (1, 20)](m10-images/k4_block_shape_en.svg)

<a id="fig-k6"></a>

#### Compute small MoE batches directly (5)

cuBLAS is fast for large matrices but needs preparation. Up to 8 tokens, MMVQ is faster because it needs none.

![Compute small MoE batches directly (5)](m10-images/k6_small_batch_en.svg)

<a id="fig-k5"></a>

#### Run 2 blocks per SM (66)

One M10 GPU has 5 SMs (groups of compute units). Using less shared memory lets each SM run 2 blocks at once. The attention kernel at 32k context goes from 1381 us to 651 us.

![Run 2 blocks per SM (66)](m10-images/k5_two_blocks_en.svg)

### How: 2. Fewer launches and less waiting

<a id="fig-l1"></a>

#### Record and replay (2)

CUDA graphs record a sequence of kernels and run all of it with one call. This was off by default on Maxwell, and is now on.

![Record and replay (2)](m10-images/l1_graphs_en.svg)

<a id="fig-l2"></a>

#### Give work to all GPUs, then wait (36)

In prompt processing, the CPU must read which experts the MoE layer uses, so it waits for the GPU. Before, this also held back the work for the other GPUs, and the GPUs ran one after another.

![Give work to all GPUs, then wait (36)](m10-images/l2_issue_order_en.svg)

<a id="fig-l3"></a>

#### Merge launches (49, 68)

68 merges products that share an input into one launch. The figure shows the linear attention. 49 moves the step that maps expert numbers to local numbers into the product kernels (from 120 launches per token to 4).

![Merge launches (49, 68)](m10-images/l3_merge_en.svg)

<a id="fig-ru3"></a>

#### Merge the MTP catch-up (RU3)

The tokens that pass verification must also enter the KV cache of the MTP block. This used to take a pass of its own. Now they go into the same batch as the first step of the next draft, which saves one launch and one wait.

![One MTP round](m10-images/r1_round_en.svg)

<a id="fig-ru5"></a>

#### Only K and V while reading a prompt (RU5)

![MTP block while reading a prompt](m10-images/r3_prefill_en.svg)

<a id="fig-q7"></a>

#### Keep the draft graphs (Q7)

The first step of an MTP draft has 1 to 3 tokens and the second has 1, so the size changes all the time. Before, every change of size meant building the graph again. With one slot for each size, only the inputs change from the second time on.

![One draft graph for each number of tokens](m10-images/q4_slots_en.svg)

### How: 3. Sharing work between GPUs

<a id="fig-g1"></a>

#### Tensor split (13, 28)

Generation handles one token at a time, so with layer split more GPUs do not make it faster. Tensor split computes each layer on all GPUs, but needs many sums (AllReduce).

![Tensor split (13, 28)](m10-images/g1_tensor_split_en.svg)

<a id="fig-g2"></a>

#### Flat AllReduce (42)

In generation, each sum covers only a few KB, so the coordination takes longer than the transfer. The flat kernel uses host memory that all GPUs can access and finishes in one step. The number in each slot shows that the values belong to the current call.

![Flat AllReduce (42)](m10-images/g2_flat_en.svg)

<a id="fig-ru4"></a>

#### Two-phase flat AllReduce (RU4)

In the one-step version every GPU reads the values of all 8 GPUs. MTP verifies 3 tokens, so the data is 3 times larger, and it used to exceed the size limit and go to NCCL. When each GPU adds only its own 1/8, a GPU reads about 2 tensors for any number of GPUs.

![Two-phase flat AllReduce](m10-images/r2_two_phase_en.svg)

<a id="fig-g3"></a>

#### Assign whole experts (46)

There are 256 experts, and each token uses only a few. When every expert is cut into slices, all GPUs must work on all the experts in use, which means many small computations. Assigning whole experts reduces that number.

![Assign whole experts (46)](m10-images/g3_experts_en.svg)

<a id="fig-g4"></a>

#### Split the shared expert (67)

Every token uses the shared expert. Before, all GPUs held a full copy and did the same work.

![Split the shared expert (67)](m10-images/g4_shared_expert_en.svg)

<a id="fig-lc"></a>

#### Share attention between all GPUs (LC)

This model has only 2 K/V heads. Tensor split assigns whole K/V heads to GPUs, so only 2 of the 8 GPUs computed each full-attention layer. Now 4 GPUs hold each K/V head, and every GPU does 1/8 of the work.

![Which GPUs compute attention](m10-images/fig1_placement_en.svg)

In **prompt processing**, most of the time goes to multiplying Q by K, so the GPUs share the Q heads. Each GPU writes zeros for the heads it does not compute. The AllReduce that was already there then sums the parts into the full result.

![Sharing the Q heads in prompt processing](m10-images/fig2_heads_en.svg)

In **generation**, most of the time goes to reading K/V from memory. Splitting the Q heads would not reduce the reads, so the GPUs share the K/V rows. The softmax needs the global maximum and denominator, so the GPUs exchange only these two values. This is used when the context is longer than about 4096 tokens.

![Sharing the K/V rows in generation](m10-images/fig3_rows_en.svg)

The formulas and the time breakdown are in the [long-context report](../report/2026-12-26_003211_m10_long_context.md) (Japanese).

<a id="fig-q1"></a>

#### Read only the selected rows (Q1)

The attention of Qwen4 selects about 2,048 rows of the context and uses only those. Before, Maxwell read all the rows and threw the others away. With a list of the selected row numbers, the amount to read no longer grows with the context.

![Attention that reads only the selected rows](m10-images/q1_rows_en.svg)

<a id="fig-q2"></a>

#### Share the row lists (Q2)

![K/V copies and shared row lists](m10-images/q2_replicas_en.svg)

<a id="fig-lp1"></a>

#### Reuse registers in attention (LP1)

Before, each small piece of work loaded both K and Q from shared memory. Now Q and the running sums stay in registers, and one K row serves 8 queries. When the lanes add up the scores, each lane keeps its values in its own order, so no instructions are needed to select what to send and what to keep.

![Register tiling](m10-images/n1_register_tiling_en.svg)

<a id="fig-pp1"></a>

#### Compute the experts in one launch (PP1)

In prompt processing, the number of tokens for each expert changes with every batch. Before, the CPU read these numbers and launched the work for each expert. Now the GPU counts them and builds a work table, and up, gate and down take one launch each. The weights become fp32 in registers, and up to 16 columns share them.

![Compute the experts in one launch](m10-images/p1_one_launch_en.svg)

An earlier attempt (18) was slow because it read the input again for every 32 rows. In PP1 one block computes 512 rows, so there is little to read again.

<a id="fig-lp2"></a>

#### Send the inputs to all GPUs at the same time (LP2)

The attention mask is a table of queries by context length, tens of MB with a long context. It was sent to one GPU after the other, with a wait each time. Now all transfers start together, followed by a single wait.

![Parallel mask upload](m10-images/n2_parallel_upload_en.svg)

<a id="fig-pp2"></a>

#### Balance the load with copies of the experts (PP2)

Some experts are much more popular than others. The busiest GPU computed about twice the average number of columns, and the other GPUs waited for it. A GPU that also holds the experts of its neighbour can take over a part of that work.

![Balance the load with copies of the experts](m10-images/p2_expert_copies_en.svg)

The figure is computed from the real column counts of one layer of the benchmark batch. Each GPU passes work only to its neighbour, but passing it along the chain also uses the free time of GPUs further away. The busiest GPU goes from 1021 to 604 columns, as the mean over 40 layers (the average GPU has 512). This costs 2.0 GiB more VRAM per GPU.

<a id="fig-q6"></a>

#### Use the expert copies in generation too (Q6)

![Balance the work with the expert copies](m10-images/q3_ring_en.svg)

Details of PP1 and PP2 are in the [prompt processing report](../report/2026-12-27_014827_m10_prompt_processing.md) (Japanese). Details of LP1 and LP2 are in the [long-context prompt processing report](../report/2026-12-26_183424_m10_long_context_pp.md) (Japanese).

## Tried but not adopted

| # | Change | Result |
|---|---|---|
| 3 | fp32 dot products in MMVQ for Q4_0 / Q8_0 | Slower (Q8_0 was later improved in a different way, see 62) |
| 6 | Fuse matrix-vector products with the operations that follow | 7% fewer launches, but generation about 1% slower |
| 7 | Enable the quantized batch path (MMQ) | +2.4% with tensor split, -4.5% with layer split |
| 11 | Change the column limit of the custom matrix multiplication | The current 256 is fine |
| 18 | Compute all experts in one launch (first attempt) | 2 to 8 times slower. Redone and adopted as PP1 |
| 27 | Issue work from one thread per GPU | Generation 3 to 5% slower |
| 33 | Overlapped speculative decoding with a small model on another GPU | Slower than the main model alone |
| 41 | Upload inputs asynchronously | No difference with an empty context. It helps with a long context, so LP2 adopted it later |
| - | Split the hyper-connections of Qwen4 between the GPUs by token (`LLAMA_SPLIT_HC`) | No change for prompts, reverted |
| - | Reorder the Q8_0 weights to read them 16 bytes at a time | No gain, the memory bandwidth is already the limit |
| - | Stop MTP drafts with a low confidence (`--spec-draft-p-min`) | Slower at every value: the number of tokens to verify changes, so graphs are rebuilt more often |

## Usage

```bash
# build (build NCCL from source with NVCC_GENCODE=sm_50 first)
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=<nccl>/include -DNCCL_LIBRARY=<nccl>/lib/libnccl.so
cmake --build build -j 16

# run on 8 GPUs
export GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 NCCL_PROTO=Simple
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./build/bin/llama-server -m <model.gguf> -ngl 99 -sm tensor -fa 1 -b 2688 -ub 1344
```

| Environment variable | Meaning | Default |
|---|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | Use the dedicated kernel to reduce small data (3 or more GPUs) | NCCL |
| `LLAMA_SPLIT_EXPERTS=1` | Assign whole experts to GPUs | Off |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | Share the attention work between all GPUs when there are more GPUs than K/V heads (Qwen3.5 / 3.6 / Qwen4, even tensor split, CUDA only). Does not work with imatrix | Off |
| `LLAMA_SPLIT_EXPERT_REPLICAS=1` | Keep a copy of the experts on the neighbour GPU (PP2). Needs `LLAMA_SPLIT_EXPERTS=1`, an even tensor split, 3 or more GPUs of the same model, and Q4_K / Q5_K experts. The expert weights take twice the memory | Off |
| `GGML_CUDA_NO_MMV_Q8_0=1` | Do not use the kernel from 62 (for comparison) | Used |
| `GGML_CUDA_NO_MMV_F=1` | Do not use the kernel from 69 (for comparison) | Used |
| `GGML_CUDA_NO_MMV_N=1` | Do not use the 2 to 4 token kernels from RU1 (for comparison) | Used |
| `GGML_CUDA_FA_PP=0` | Do not use the kernel from LP1 (for comparison) | Used |
| `GGML_CUDA_MMID_BATCH=0` | Do not use the kernels from PP1 (for comparison) | Used |
| `GGML_CUDA_MMID_RING=0` | Do not use the load balancing from Q6 (for comparison) | Used |
| `LLAMA_GRAPH_SLOTS=0` | Do not keep the graphs from Q7 (for comparison) | Used |

### What to choose

- **One user:** 8 GPUs + MTP (`--spec-type draft-mtp --spec-draft-n-max 2`, needs the MTP version of the model). Measured before RU1 to RU6, the mean over 6 prompts was 46.1 t/s, against 41.1 t/s without MTP
- **Mostly Japanese text:** before RU1 to RU6 it was faster without MTP (41.3 t/s, against 36.5 t/s with MTP). Not measured again since
- **Two or more users at the same time:** two instances with 4 GPUs each, without MTP

Most measurements use Qwen3.6-35B-A3B. 46 and 67 only help MoE models. The effect on other GPUs has not been tested.

## More details (Japanese)

- [Final report](../report/2026-12-25_173146_m10_final_report.md): comparison with the original code, long run, how to reproduce
- [Long-context report](../report/2026-12-26_003211_m10_long_context.md): how attention is shared, and measurements
- [Long-context prompt processing report](../report/2026-12-26_183424_m10_long_context_pp.md): how LP1 and LP2 work, and the results (Japanese)
- [Prompt processing report](../report/2026-12-27_014827_m10_prompt_processing.md): how PP1 and PP2 work, and the results
- [Real-use speed report](../report/2026-12-28_132249_m10_real_use_speed.md): how RU1 to RU6 work, and the results
- [Qwen4 report](../report/2027-01-01_010402_m10_qwen4_speed.md): how Q1 to Q9 work, and the results (Japanese)
- [Log of measures](../experiments/m10/STATE.md): results and decisions for about 70 measures
- [Results of each measure](../experiments/m10/results/)
- [Measurements and research before the work](../report/2026-12-13_195652_m10_maxwell_baseline.md)

## Credits

0.5 is a port of the patch `02-cuda-nodp4a.patch` from [sacroferno/llama-cpp-nodp4a-opt](https://github.com/sacroferno/llama-cpp-nodp4a-opt) (MIT License). The kernels in 16, 64, 65, 62, 69 and 66 build on it.
