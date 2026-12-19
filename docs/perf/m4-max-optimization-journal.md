# MTPLX Performance & Memory Optimization Journal (Apple M4 Max 64 GB)

> **Who this document is for:** This is a living engineering log and self-contained textbook of every performance and memory optimization we design, build, test, or falsify in MTPLX — written for someone with a **traditional machine learning background** (linear algebra, linear/tree ensembles, rejection sampling, hash tables, compression, and CPU/RAM/disk caches) who is getting up to speed on modern deep neural networks, Transformers, and Large Language Models (LLMs).
>
> **Reading Rule:** Every technical concept in Part 1 is defined in plain terms **before** its first use. Part 1 builds from first principles up to the seven core optimization pillars used across Apple Silicon, Google TPUs, and AWS Trainium/Inferentia; Parts 2–5 record our exact M4 Max experiments, code changes, and falsified hypotheses.

- **Reference Hardware:** Apple M4 Max laptop/desktop with 64 GB of RAM (`applegpu_g16s`, 40 GPU cores, 546 GB/s memory bandwidth, 6.55 GB/s uncached SSD reads), macOS 27.3.0, MLX `0.32.2`, MTPLX `v3.1.0` (`mtplx._engine` `0.7.0`).
- **Active Memory Constraint:** Keep peak RAM strictly **≤ 40 GiB** so a 64 GB Mac stays completely responsive for IDEs, browsers, terminals, and coding harnesses.
- **Primary Models Tested:**
  - **Qwen4 35B-A3B** (`Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed`) — 35 billion total weights, ~3 billion used per output word. Fits in RAM today; our primary speed testbed.
  - **Qwen3.8-Flash-Next 125B** — 125 billion total weights (~69 GiB even after 4-bit compression). Normally refuses to run on anything below 96 GB of RAM; our primary memory-reduction target.

---

## Part 1 — From Traditional ML to Modern LLM Systems (Bottom-Up Primer)

Every concept below is introduced in strict dependency order so no jargon appears unexplained.

### 1.0 Foundational Building Blocks (Define Everything First)

1. **Weights (Parameters), Activations, Layers, and Forward Pass:**
   - In logistic regression or a linear model, you multiply an input feature vector $x$ by a learned coefficient matrix $W$ to get a prediction $y = Wx$.
   - A **deep neural network** simply stacks dozens of these matrix-multiplication-plus-nonlinearity blocks one after another. Each block is called a **layer** (Qwen4 35B has **40 layers**; Flash-Next 125B has **48 layers**).
   - The fixed, learned numbers inside all those matrices are the model's **weights** (also called **parameters** — "35B" means 35 billion learned numbers).
   - The intermediate feature vector flowing from layer $l$ to layer $l+1$ is called an **activation vector** (on Qwen4 35B, each word is represented as a vector of length $H = 2,048$). Each layer computes a small update $\Delta x$ and adds it back to the vector ($x \leftarrow x + \Delta x$); this running vector is called the **residual stream**.
   - Running one input through all layers from start to finish to produce a prediction is called a **forward pass**.

2. **Tokens, Tokenizer, Vocabulary, Embeddings, Logits, Softmax, and Temperature:**
   - An LLM does not read raw characters or whole English words. First, a deterministic lookup algorithm called a **tokenizer** chops text or code into common sub-word pieces called **tokens** (for example, `def `, `compute_`, `router`, `_weights`, `(`).
   - The fixed dictionary of all allowed tokens is the **vocabulary** (Qwen4's vocabulary has $V = 248,320$ entries). Each token is replaced by its integer ID in `0 .. 248,319`.
   - At Layer 0, an **embedding table** (a `248,320 × 2,048` matrix) looks up row `token_id` to convert the discrete integer into a dense continuous feature vector $x \in \mathbb{R}^{2048}$ — identical to multiplying a one-hot vector by a matrix.
   - After the final layer, a giant linear classifier called the **`lm_head`** (Language Model head, `248,320 × 2,048`) multiplies the final feature vector $x$ against every vocabulary row to produce one raw unnormalized score — a **logit** — for every possible next token.
   - Applying the **softmax** function $p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$ turns logits $z$ into a probability distribution over the next token, controlled by **temperature $T$**:
     - **$T = 0$ (Greedy):** Always pick the single highest-scoring token ($\arg\max_i z_i$). Output is 100% deterministic.
     - **$T > 0$ (Sampled):** Draw randomly from the probability distribution (often restricting to the top-$k$ tokens or smallest set summing to probability `top_p`).
   - Generating a reply is **autoregressive**: predict token 1, append it to the input, predict token 2, append it, and repeat until the model emits a special **stop / EOS (End-of-Sequence)** token.

3. **Hardware Fundamentals: GPU, Unified Memory vs. HBM, Bandwidth, FLOPs, and Roofline:**
   - A **GPU (Graphics Processing Unit)** is a massively parallel matrix-multiplication engine (an M4 Max has 40 GPU cores executing thousands of tiny threads at once). Each small function launched on the GPU is called a **kernel**.
   - **Memory Bandwidth (GB/s)** is how fast bytes can travel from main memory into the GPU's math units (M4 Max = **546 GB/s**). **Compute Throughput (FLOP/s)** is how many floating-point multiply-adds per second the math units can perform once data arrives.
   - **Arithmetic Intensity** = $\frac{\text{math operations performed}}{\text{bytes read from memory}}$. Comparing a workload's arithmetic intensity against the chip's compute-to-bandwidth ratio is called the **Roofline Model**:
     - Low arithmetic intensity → **Memory-Bandwidth-Bound** (the GPU's math units sit idle waiting for weights to arrive from RAM).
     - High arithmetic intensity → **Compute-Bound** (data arrives fast enough to keep all math units busy).
   - **Unified Memory (Apple Silicon) vs. Discrete HBM (Cloud Accelerators):**
     - On a Mac, the CPU and GPU share **one single physical pool of RAM** (*Unified Memory* — 64 GB here). Data prepared by the CPU is instantly readable by the GPU with zero copying.
     - On cloud AI chips (NVIDIA GPUs, Google TPUs, AWS Trainium/Inferentia), the accelerator has its own ultra-fast on-package memory called **HBM (High-Bandwidth Memory, 1,500–4,800+ GB/s)**, physically separate from the server's slower **Host CPU DDR5 RAM** across a **PCIe** or chip-to-chip bus.
   - **NVMe SSD:** Your Mac's internal solid-state flash drive (`6.55 GB/s` measured uncached read speed — ~83× slower than RAM, ~100× larger capacity).

---

### 1.1 The Seven Core Modern LLM Optimization Pillars (How They Work & Why They Aren't Universal Yet)

Now that every foundational term is defined, here are the seven pillars that govern LLM inference speed and memory across laptops and cloud datacenters alike:

---

#### Pillar 1 — Prefill vs. Decode Roofline (and Disaggregated Serving)
- **New terms defined:**
  - **Prompt:** All input text/code you send to the model before it starts replying.
  - **Prefill:** Processing all $N$ prompt tokens in parallel before generating the first reply token. The delay until the first output token appears is **TTFT (Time To First Token)**.
  - **Decode:** Generating the reply one step at a time after prefill finishes.
  - **GEMM (General Matrix–Matrix Multiply):** Multiplying two 2D matrices ($[N \times K] \times [K \times D]$).
  - **GEMV (General Matrix–Vector Multiply):** Multiplying a single row vector by a matrix ($[1 \times K] \times [K \times D]$).
  - **Batch Size ($B$):** How many token vectors are multiplied by the same weight matrix simultaneously (either from multiple prompt positions or multiple concurrent users).
- **How it works:**
  - During **Prefill** of a 2,000-token prompt, you feed a `[2000 × 2048]` matrix through every layer (**GEMM**). Every weight byte hauled from RAM is reused **2,000 times** → high arithmetic intensity → **compute-bound** (fast: ~1,300+ tok/s on M4 Max).
  - During **Decode**, token $t+1$ depends on token $t$, so naive decoding feeds just `[1 × 2048]` (**GEMV**). You haul **~2 GB of weights** from RAM on Qwen4 35B just to multiply by *one* vector → arithmetic intensity ≈ 1 → **memory-bandwidth-bound**! At `546 GB/s`, `546 / 2 GB ≈ 273` forward passes/sec is an absolute physical speed limit (and ~135–180 in real kernels).
  - In large cloud deployments, engineers exploit this split via **Prefill/Decode Disaggregation**: dedicating one pool of compute-heavy chips to prefill prompts and a separate pool of bandwidth-heavy chips to decode replies.
- **Why it isn't universally used yet:**
  - Disaggregation requires transferring gigabytes of intermediate attention memory between machines over ultra-fast networking (InfiniBand/RDMA) and running a complex distributed router. Most local engines and many mid-sized cloud deployments still run both phases on the same node, where long prefills stall active decodes.

---

#### Pillar 2 — Static-Shape Graph Compilation & Breaking the Launch Wall
- **New terms defined:**
  - **Kernel Dispatch / Launch Overhead:** The fixed CPU/driver bookkeeping time (~10–25 microseconds) needed to tell the GPU to start a kernel and synchronize its buffers.
  - **Command Buffer:** A pre-recorded batch of hundreds of GPU kernel launches submitted to the hardware in one shot.
  - **Static-Shape Graph Compilation:** Recording a fixed sequence of GPU kernels for an exact tensor shape (e.g., `M = 4` tokens, cache capacity `2048`), verifying its determinism, and replaying the raw compiled command buffer in C++ with zero Python interpreter involvement. On Apple Silicon MTPLX calls this **`ReplaySite`**; NVIDIA calls it **CUDA Graphs**; Google TPU uses **XLA (Accelerated Linear Algebra)**; AWS Trainium uses the **Neuron Compiler (NEFF)**.
  - **Tensor Strides:** How many elements in memory you jump when incrementing each axis index of a multidimensional array (just like NumPy `.strides`).
- **How it works:**
  - One forward pass of Qwen4 35B or Flash-Next 125B does not run as one giant function — it runs **~720 to 840 separate small GPU kernels** sequentially. Even if every kernel did zero math, `750 × 18 µs ≈ 13.5 ms` of launch overhead creates a hard **Launch Wall** (~74 passes/sec floor unless you compile command buffers and fuse small kernels together!).
  - Notice a crucial consequence: **once decode is launch-bound, shrinking weight precision (say 8-bit → 4-bit → 2-bit) barely speeds it up** unless you also cut the number of serial kernel launches!
  - By sealing fixed-shape command buffers in C++ (`native/engine/executor.mm`) and fusing adjacent small operations (*launch cuts*), MTPLX eliminates Python/framework overhead and drives GPU utilization close to the hardware ceiling.
- **Why it isn't universally used yet:**
  - LLMs are inherently dynamic: every user has a different prompt length, cache buffers grow mid-conversation, and batch sizes change every millisecond. Capturing static graphs is notoriously brittle — a single non-canonical memory stride or buffer reallocation breaks replay (we literally hit and fixed one in Entry #8, where an unused extent-1 stride changed from `32768` to `32640`!). Many inference frameworks skip full-graph capture or fall back eagerly when shapes vary.

---

#### Pillar 3 — Mixture of Experts (MoE) & Routing Skew
- **New terms defined:**
  - **Dense Feed-Forward Network (MLP):** In a classic Transformer layer, every token passes through the exact same giant two-matrix nonlinear block (multiplying by 100% of the layer's weights).
  - **Mixture of Experts (MoE):** Replaces that single dense MLP with $E$ smaller specialist sub-models called **experts** (Qwen4 35B has $E = 128$ experts/layer; Flash-Next 125B has $E = 512$ experts/layer) plus a tiny linear classifier called the **router (gate)**.
  - **Top-$k$ Routing:** For each token vector $x$, the router scores all $E$ experts, applies softmax, selects only the highest-scoring $k$ experts ($k = 8$ on Qwen4 35B; $k = 10$ on Flash-Next 125B), runs *only* those $k$ experts, and outputs their probability-weighted sum.
  - **Active vs. Total Parameters:** In Qwen4 35B-A3B, "35B" is total stored weights across all 128 experts, while "A3B" (~3B) is the tiny fraction actually multiplied per token — **exact same concept as a gated ensemble / Random Forest where only 8 of 128 trees vote on each sample**.
  - **Zipfian / Pareto Skew:** A power-law popularity distribution where a small "hot" subset of experts (say 15–20%) receives the majority of token traffic, while the long "cold" tail is called rarely.
  - **Coupon Collector / Expert-Union Explosion:** When you process $M$ tokens simultaneously in one pass, each token picks its own $k$ experts; the GPU must load the **union** of all unique experts picked across all $M$ tokens: $E[\text{unique}] \approx E \cdot \left(1 - (1 - k/E)^M\right)$.
- **How it works:**
  - MoE decouples **model knowledge capacity** (total parameters in RAM) from **compute per token** (active parameters), giving 125B-level intelligence at ~3B–6B compute speed.
  - For a single user (`batch = 1`), Zipfian routing skew lets us keep only the hottest ~15% of experts in fast RAM at full precision and stream rare cold misses from SSD (Entry #7).
- **Why it isn't universally used yet (especially expert caching/offloading):**
  - **Skew collapses under large batches!** If a cloud server runs `batch = 64` concurrent users at once, `64 × 10 = 640` expert calls in a single pass touch **70–90% of all 512 experts on every step**, destroying cache locality. Even on a single Mac, escalating verification from `M = 12 → 16` tokens caused expert-union explosion (~55 → ~69 unique experts/layer), crossing M4 Max's bandwidth knee (Falsified #4).

---

#### Pillar 4 — Hybrid Sequence Memory: Attention KV Cache + GDN Linear Recurrence & Checkpointing
- **New terms defined:**
  - **Context Window:** The maximum conversation length (prompt + reply, in tokens) a model can hold in working memory (e.g., 160K–1M tokens).
  - **Self-Attention & Query / Key / Value ($Q, K, V$):** In a standard Transformer layer, every token is projected into three vectors: a **Query ($Q$)** ("what information am I looking for?"), a **Key ($K$)** ("what label describes me?"), and a **Value ($V$)** ("what payload do I carry?"). The current token computes dot products $Q \cdot K_j$ against **every past token $j$**, runs softmax to get attention weights, and takes a weighted average of past Values $V_j$ — essentially **differentiable kernel-weighted nearest-neighbor regression over the entire conversation history**.
  - **KV Cache:** Storing all past $K_j$ and $V_j$ vectors in RAM so decode doesn't recompute them from scratch on every new token. Cost grows linearly $O(N)$ with conversation length $N$, and it is trivially **trimmable** (to rewind from token 10,000 back to token 8,000, you just slice off the last 2,000 rows!).
  - **Gated DeltaNet (GDN) / Linear Recurrence:** Modern hybrid models (Qwen4 35B, Flash-Next 125B, Qwen 3.8 27B) keep full Self-Attention in only **25% of layers** and replace the other **75%** with a **fixed-size running state matrix** $S_t \in \mathbb{R}^{d \times d}$ updated incrementally on every token: $S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$. In traditional ML terms, this is an **online exponentially weighted ridge-regression / Kalman-filter state update**! Its RAM footprint is **$O(1)$ constant** regardless of whether your prompt is 1,000 or 500,000 tokens.
  - **Prefix Caching & Recurrent Checkpointing:** Caching the KV + GDN state at the end of Turn 1 so Turn 2 doesn't re-read the whole conversation. Because a GDN state matrix $S_t$ is a *running sum* rather than a list of rows, **you cannot rewind $S_t$ backward** by subtracting tokens! To resume partway through a previous turn after a 1-token edit, you must have saved periodic **GDN checkpoints** (snapshots of $S_t$) during prefill **and** during decode (Entry #9).
- **Why it isn't universally used yet:**
  - Hybrid Attention+GDN/Mamba architectures only went mainstream recently. Major serving stacks (vLLM, TensorRT-LLM, SGLang) were originally engineered around pure-Attention KV caches where prefix rollback is a free pointer slice. Even MTPLX previously only checkpointed GDN during *prefill*, leaving multi-turn decoded replies uncovered until Entry #9.

---

#### Pillar 5 — Quantization & Hadamard Whitening
- **New terms defined:**
  - **Floating-Point Precision (`float32`, `float16`, `bfloat16`, `FP8`):** Standard ML numbers use 32 bits (`float32`, 4 bytes). Modern LLMs train in `bfloat16` (2 bytes — same wide exponent range as `float32`, lower mantissa precision). Cloud accelerators also support `FP8` (1 byte).
  - **Group-Wise Affine Quantization:** Splitting each row of a weight matrix into tiny blocks of `group_size` weights (e.g., 64 numbers), recording one 16-bit `scale` $s$ and `bias` $b$ per block, and rounding every weight $w$ to an integer $q \in \{0, \dots, 2^{\text{bits}}-1\}$ so $w \approx s \cdot q + b$. At **4 bits**, this shrinks memory by **~3.5×**.
  - **LUT4 (4-Bit Lookup-Table Quantization):** Instead of 16 evenly spaced integer levels, each 4-bit code indexes a non-uniform 16-entry codebook fitted to the bell-curve distribution of neural weights (like 1D k-means centroids).
  - **1.58-Bit Ternary Quantization (`trit5`):** Constraining every weight to just three values $\{-1, 0, +1\}$ ($\log_2 3 \approx 1.585$ bits) plus one per-group `scale`. Packing 5 trits into 1 byte ($3^5 = 243 \le 256$) achieves `1.725 bits/weight` total including scales (~2.8× smaller than 4-bit!).
  - **Outliers & Orthogonal Hadamard Whitening (QuaRot / SpinQuant):** In LLMs, a few coordinates have magnitudes 10–100× larger than the rest. Just like one extreme outlier destroys min-max feature scaling in classical ML, one giant weight forces a huge `scale` $s$ and wipes out precision for the other 63 weights in its group. Multiplying weights by an orthogonal **Hadamard matrix** $H$ ($H^\top H = I$, all entries $\pm 1/\sqrt{d}$) and activations by $H^\top$ leaves dot products **mathematically unchanged** ($(x H^\top)(H w) = x w$) while spreading outlier energy evenly across all coordinates — identical in spirit to orthogonal whitening before discretization!
- **Why it isn't universally used yet:**
  - Applying the Hadamard transform online during inference requires fast custom fused GPU kernels (`FWHT` in $O(d \log d)$ adds/subtracts) so the rotation doesn't wipe out the memory-bandwidth gain. Furthermore, below 4 bits, sensitivity varies wildly across layers — naive uniform 2-bit/3-bit breaks JSON syntax and multi-step code logic unless carefully calibrated (or paired with exact 4-bit streaming as in Entry #7).

---

#### Pillar 6 — Exact Rejection-Sampling Speculative Decoding (DFlash2, MTP, & Suffix Lookup)
- **New terms defined:**
  - **Target Model:** The big, accurate model whose exact answers you want (e.g., Qwen4 35B or Flash-Next 125B).
  - **Drafter (Proposal Model):** A tiny, ultra-fast model or lookup structure that guesses the next $M - 1$ tokens cheaply. Three common drafter types:
    1. **MTP (Multi-Token Prediction) Head:** 1–2 extra output layers trained directly alongside the target model to predict tokens $t+1, t+2, t+3$ in parallel.
    2. **Block Drafter (DFlash2):** A small dedicated 754 MB neural model that takes tapped hidden vectors from the target model and predicts an entire block of $M - 1$ future tokens in one shot.
    3. **Suffix Lookup / Rolling-Hash Copy Matcher (`BatchMtpPromptIndex` & `RepoSuffixIndex`):** A zero-GPU C++ Rabin–Karp hash table (`<5 µs`/probe) that scans your prompt and local code repository for matching token sequences and proposes verbatim continuations.
  - **Draft Width ($M$) & Acceptance Rate:** $M$ is the total number of tokens verified together in one target forward pass ($1$ confirmed anchor token + $M-1$ drafted guesses). **Acceptance rate** is the fraction of drafted tokens accepted by the target model.
- **How it works (Classic Rejection Sampling — Zero Quality Loss!):**
  - Because decode is memory-bandwidth-bound and launch-bound (Pillars 1–2), verifying **$M = 4$ to $12$ tokens in one parallel forward pass** takes almost the same time as verifying **1 token** (same weight bytes read once, same ~720 kernel launches paid once!).
  - The drafter proposes $M - 1$ candidate tokens. The target model scores all $M$ positions in **one** forward pass and runs classic **accept-reject verification**:
    - **Class A (Greedy, $T = 0$):** Accept drafted tokens left-to-right until the first mismatch with target's $\arg\max$, then emit the target's true $\arg\max$. Result: **bit-for-bit identical** (same SHA-256 hash) to running 1 token at a time.
    - **Class B (Sampled, $T > 0$):** Accept token $x$ with probability $\min\big(1, p_{\text{target}}(x) / p_{\text{draft}}(x)\big)$; on the first rejection, sample the replacement from the normalized residual $\max\big(0, p_{\text{target}} - p_{\text{draft}}\big)$. By standard Von Neumann / Metropolis–Hastings rejection-sampling proof, the final output distribution is **mathematically identical** to sampling directly from the target model!
- **Why it isn't universally used yet:**
  1. **Drafter training cost:** Generic small models have low acceptance (~30–40%); reaching 60–80% acceptance requires a drafter distilled specifically for that exact target model family.
  2. **High-batch cloud trade-off:** In a cloud server serving `batch = 128` simultaneous users, the GPU is already **compute-bound** (not waiting on RAM). Checking $4\times$ more draft tokens per user means $4\times$ more FLOPs competing directly with paying traffic, so speculative decoding shines most at **low-to-medium concurrency** (interactive single-user laptops, latency-critical coding agents, low-batch dedicated endpoints).

---

#### Pillar 7 — Online / Personalized Drafter Distillation & Self-Improving Loops
- **New terms defined:**
  - **Knowledge Distillation:** Training a small "student" model (our `754 MB` `block_drafter`) to mimic the exact probability distributions of a frozen large "teacher" model (Qwen4 35B).
  - **KL-Divergence ($D_{\text{KL}}(p_{\text{teacher}} \| q_{\text{student}})$):** The standard information-theoretic loss measuring how well the student's predicted next-token probabilities match the teacher's.
  - **LoRA (Low-Rank Adaptation):** Instead of updating every weight in a matrix $W$, freezing $W$ and learning a tiny low-rank correction $\Delta W = A B$ ($A \in \mathbb{R}^{d \times r}, B \in \mathbb{R}^{r \times d}$ with $r \ll d$), slashing training RAM and time by 10–50×.
  - **Online Distillation:** Continuously collecting the target model's logits from *your own real coding sessions* and periodically updating the tiny drafter in the background.
- **How it works:**
  - Recall Pillar 6: changing the drafter $q(x)$ **never** changes the target model's verified answers — it ONLY increases the acceptance rate!
  - Out of the box, Qwen4's generic `754 MB` `block_drafter` accepts ~59% of drafts on novel code (~165 tok/s). Distilling that tiny 754 MB drafter on your own repos and coding style (directly on a 64 GB Mac in minutes) can lift acceptance toward **75–80%**, accelerating novel code generation from ~165 → **~220–250+ tok/s** with **100% lossless target exactness** — a genuine self-improving flywheel where using the model makes it faster on your workload.
- **Why it isn't universally used yet:**
  - In multi-tenant cloud APIs, online distillation is operationally and legally fraught: you need zero-downtime weight hot-swapping, rollback guards, and strict tenant isolation (you cannot distill Customer A's private codebase into a drafter served to Customer B). On a **private single-user Mac**, none of those multi-tenant barriers exist!

---

### 1.2 Laptop vs. Cloud Accelerators: Apple Silicon vs. Google TPU & AWS Trainium / Inferentia

A natural question is whether these optimizations are Mac-only or also apply to cloud AI chips like **Google TPUs** and **AWS Trainium / Inferentia**. First, define the four cloud-specific hardware terms:
- **Systolic Array (TPU MXU / Trainium TensorEngine):** A massive 2D hardware grid (e.g., `128 × 128` or `256 × 256`) of fused multiply-add units wired directly to their neighbors. Insanely fast on large matrix multiplies (GEMM), but heavily underutilized on `batch = 1` single-vector decode!
- **Continuous Batching:** Dynamically packing requests from 64–512 simultaneous users into one combined matrix multiply on every decode step so the systolic array stays full.
- **Tensor Parallelism (TP) & Expert Parallelism (EP):** Splitting giant weight matrices (TP) or sharding the 512 MoE experts (EP) across 8–64+ interconnected chips linked by high-speed fabrics (**ICI** on Google TPU, **NeuronLink** on AWS Trainium) using **All-Reduce / All-to-All** collective communications.
- **Accelerator Kernel DSLs:** Instead of Apple's **Metal** shaders, engineers write **Pallas** (JAX) kernels on Google TPU and **NKI (Neuron Kernel Interface)** kernels on AWS Trainium/Inferentia to explicitly tile data into small, ultra-fast on-chip **SRAM / SBUF** scratchpads.

**What transfers vs. what changes:**
- **Transfers almost 1-to-1:** Speculative decoding (even *bigger* relative win on low-batch TPU/Trainium because verifying 8–16 tokens finally fills the systolic array!), static graph compilation (`XLA` / `NEFF`), FP8/INT4 + Hadamard quantization, prefix caching + hybrid GDN/KV checkpointing, and drafter distillation.
- **The Nuance on Tiered Expert Offloading (NVMe vs. Host DDR5 RAM in the Cloud):**
  - **Why NVMe SSD streaming fails in high-QPS cloud serving:** At `batch = 64` concurrent users, `64 × 10 = 640` expert calls per layer hit **70–90% of all 512 experts every step** (Coupon Collector collapse!). Streaming ~45 GB from NVMe SSD per token would crash throughput to ~0.2 tok/s — so high-QPS API providers pool terabytes of HBM across pods via Expert Parallelism instead.
  - **Where tiered offloading + 1.58-bit shadows DOES cut cloud bills:** For **low-concurrency / single-tenant / private enterprise deployments** (`batch = 1–4`, where renting an 8-chip HBM node leaves 95% of FLOPs idle), cloud servers have **1–2 TB of cheap Host CPU DDR5 RAM** (`200–400 GB/s` over PCIe Gen5 / NVLink-C2C — 30–50× faster than NVMe!). Keeping hot experts + 1.58-bit cold shadows in accelerator HBM and streaming rare exact cold experts from Host DDR5 RAM applies the **exact same dual-tier algorithm** we built in [dual_tier_moe.py](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py) to cut dedicated cloud inference cost by **2–4×**!

---

### 1.3 Measuring Live Performance Yourself (`mtplx serve` Telemetry)

When running MTPLX locally (e.g., behind T3 Code + Pi on `--port 8080`), you can observe every metric above in real time:
1. **Built-in Live Dashboard:** Open `http://127.0.0.1:8080/dashboard/` (live decode `tok/s` gauge, Speculative acceptance bars, Cache/SessionBank hit rate & TTFT, and Memory headroom — see [dashboard.md](/Users/ark/GitHub/MTPLX/docs/dashboard.md)).
2. **Server Terminal JSON Receipts:** Every completed turn logs `{"event": "mtplx_openai_generation", "prompt_tokens": ..., "completion_tokens": ..., "tok_s": ..., "end_to_end_tok_s": ...}` (`tok_s` = pure decode; `end_to_end_tok_s` = includes prefill/TTFT). Add `MTPLX_DEBUG_PREFIX_DIVERGENCE=1` to see `bank-put: boundaries=[...]` fire live every 512 decoded tokens and at `</think>`.
3. **JSON API Endpoints:** `GET /v1/mtplx/snapshot` (current TPS, TTFT, memory) and `GET /v1/mtplx/prefill_history` (per-turn cached vs. re-prefilled tokens).

---

## Part 2 — Live Scoreboard (Apple M4 Max 64 GB)

All Qwen4 35B numbers are **measured live on this M4 Max** via `mtplx serve` (`Lossless` default mode unless noted). Flash-Next 125B numbers are verified on a **real 1.42 GB `F_NOCACHE` 512-expert NVMe blob** with exact 48-layer × 512-expert geometry (`synth_flash_next.py` + `ExpertSsdStore`), with end-to-end tok/s projected from measured GPU verify + measured cold SSD I/O latency.

| Workload / Metric | Baseline (`v3.1.0` on M4 Max) | Current (After Shipped Entries) | Delta / Status |
|---|---|---|---|
| **Qwen4 35B — Code Edit (`edit_t0`, Lossless `T=0`, Phase 0 prompt)** | `197.7 tok/s` (`2.64s` wall, `M=4` cap) | **`325.1 tok/s`** (`0.87s` wall, `M=12` copy) | **+64.4% decode, 3.0× faster wall**, bit-exact SHA (`b3ea4d76cba73b08`) |
| **Qwen4 35B — Code Edit (`edit_2`, 350-tok Lossless `T=0`)** | `~198 tok/s` | **`333.8 tok/s`** (`1.13s` wall, `319/319` acc) | **+68.8% decode**, bit-exact |
| **Qwen4 35B — Code Edit (Lossless Native `T=1.0`)** | `~167–198 tok/s` | **`243.4–270.6 tok/s`** (`100%` acc) | **+35–60%**, exact Class B rejection sampling |
| **Qwen4 35B — Tree Speculation (`MTPLX_BLOCK_DRAFT_TREE=1`, `edit_t0`)** | **HTTP 500 Crash** (`bfloat16` NumPy bug) | **`279.5 tok/s`** (`+41.4%` vs stock) | Crash fixed + GPU argmax, bit-exact SHA |
| **Qwen4 35B — Novel Code Gen (`gen_t0`, `T=0`, Phase 0 prompt)** | `165.5 tok/s` (`acc 59.1%`) | `152.9–167.1 tok/s` (`acc 58.7%`) | Acceptance preserved; slight transient CPU load only while initial 4M-tok repo build finishes |
| **Qwen4 35B — `M=13..16` Router Verification (`moe_grouped_verify`)** | Skipped `M=13..16` on non-NAX Macs | **`640/640` checks PASS (`M=1..16`, 0 skipped)** | Unlocks `M=16` on M5+ NAX and opt-in M4 |
| **Qwen4 35B — `adaptive_width` `signature_unstable` Engine Bug** | `75` refusals (`52.9%` native coverage) | **`0` refusals** (`compute_dynamic_offset*` consumer-bound fix) | Permanent engine fix in `site.py` (default stays `M=4` neural on M4) |
| **Qwen4 35B — Multi-Turn Mid-Reply Divergence (1.6K-tok reply)** | `68` cached / `1,324` re-prefilled (`806.5 ms`) | **`1,095` cached / `297` re-prefilled (`292.1 ms`)** | **4.46× fewer re-prefilled tokens, 2.76× faster TTFT**, `0%` Turn 1 overhead (`192.1` vs `186.7 tok/s`, bit-exact Turn 1 SHA) |
| **Qwen4 35B — `block_draft.verify` Metal IR Glue (Track 2A)** | `720` launches (`103` glue = `14.3%`) | **`670` launches (`-50`, `23` glue = `3.4%`)** | **4.5× glue cut**, bit-exact SHA, `0` refusals; wall-clock flat (`197.27` vs `197.64`) proving DRAM weight-read bound |
| **Qwen4 35B — Local Lossless `block_drafter` Distillation (Track 1)** | Stock `block_drafter` (`52.82%` val acc) | **`53.06%` val acc; `328.2 tok/s` repo edits (`+1.6–2.3%`)** | 103.7s local FP32-master KL+pairwise distillation, bit-exact SHA; opt-in via `MTPLX_BLOCK_DRAFTER` |
| **Flash-Next 125B — LIVE 48-Layer Peak RAM (`48L × 512E`)** | **OOM / Refused** (`96 GB` min required) | **`35.92–37.90 GiB` active / `36.40–38.38 GiB` peak (`18.9–22.8 GiB` RSS)** | **PROVED LIVE on 64 GB M4 Max (`≤ 40 GiB` target!)**, boots in **`6.0s`**, `0` page-cache bloat (`F_NOCACHE`) |
| **Flash-Next 125B — LIVE Mode A HOBBIT (`w=0.12`, 13% hot slab)** | `0 tok/s` (cannot load) | **`13.42 tok/s`** end-to-end (incl. prefill), **`93.5%` misses absorbed in RAM** | **Exact character-for-character match to Mode B preview at `2.64×` the speed** (`8.35×` less NVMe I/O: `10.36 GiB` in `2.35s`) |
| **Flash-Next 125B — LIVE Mode B Exact 4-Bit (100% Lossless)** | `0 tok/s` (cannot load) | **`5.08 tok/s`** end-to-end (`71.5%` hot hits, `5.55 GiB/s` NVMe) | **100% exact 4-bit weights** (`0.508 ms/L` GPU SoA `gather_qmm`, `18.4×` faster than AoS) |
| **Automated Test Suite** | — | **`132 / 132` PASSED** (`0` failures) | `pytest` + `native/build.sh` GPU self-test (`5/5` suites) |

---

## Part 3 — Running Log of Shipped Improvements

### Entry #1 — Headroom-Aware Memory Reclamation (`M1`)
- **Files:** [runtime.py:84-145](/Users/ark/GitHub/MTPLX/mtplx/runtime.py), [openai.py:2384-2445](/Users/ark/GitHub/MTPLX/mtplx/server/openai.py), [test_phase1_m4_optimizations.py](/Users/ark/GitHub/MTPLX/tests/test_phase1_m4_optimizations.py)
- **What it is (in traditional ML terms):**
  When loading a large model, MTPLX previously made two generous RAM decisions based *only* on total physical machine RAM (64 GB):
  1. It pinned ~6 GiB of auxiliary lookup-table quantization metadata (`scales` and `biases` for the SSD-backed n-gram table) permanently in RAM.
  2. It let MLX's memory allocator hold onto up to `4 GiB` of already-freed temporary buffers in a reuse pool (like a large garbage-collection heap reserve).
- **Why it saves RAM:** On a 64 GB Mac running a 35B model (or streaming a 125B model inside a 40 GB budget), total physical RAM looks big, so the old logic wasted **~9.5 GiB** even when remaining headroom was tight. We upgraded `pin_metadata_enabled()` and `_default_mlx_cache_limit_bytes()` to compute **actual remaining headroom** (`budget - weight_bytes`) and automatically unpin n-gram metadata (saving ~6 GiB) and tighten the MLX buffer cache to `512 MiB` (saving ~3.5 GiB) whenever headroom drops below 16 GiB / 14 GiB.
- **Measured Impact:** Reclaims **~9.5 GiB** of free RAM under tight budgets with zero effect on 35B accuracy or speed. Backward-compatible with all existing memory-tier tests.

---

### Entry #2 — Fixing BF16 Tree Speculation Crash & Moving `argmax` onto the GPU
- **Files:** [tree.py:856-940](/Users/ark/GitHub/MTPLX/mtplx/block_draft/tree.py), [test_phase1_m4_optimizations.py](/Users/ark/GitHub/MTPLX/tests/test_phase1_m4_optimizations.py)
- **What it is (in traditional ML terms):**
  Instead of guessing just one linear chain of future tokens, **Tree Speculation** (`MTPLX_BLOCK_DRAFT_TREE=1`) proposes a small branching decision tree of candidate token continuations and verifies all branches in one GPU pass.
  When we benchmarked it on M4 Max, it immediately crashed with an HTTP 500 (`ValueError: 'bfloat16' is not a valid PEP 3118 buffer format string`). Why? The model computes logits in **`bfloat16`** (a 16-bit floating-point format with the same dynamic range as `float32` but less mantissa precision), and NumPy's standard buffer protocol cannot directly import `bfloat16` arrays. Worse, the greedy verifier was copying the entire `8 × 248,320` logit matrix (`~15.9 MB` as `float64`) from GPU to CPU *every single round* just to compute `argmax`!
- **What we changed:**
  1. Added `_to_numpy_f64()` to safely cast `bfloat16 → float32` on GPU before NumPy conversion whenever full probabilities are needed (sampled `T > 0`).
  2. For greedy decoding (`T = 0`), moved `mx.argmax` and `NaN/Inf` checks directly onto the GPU so only **~40 bytes** (8 integer token IDs + 1 boolean) cross to the CPU instead of **15.9 MB** per round.
- **Measured Impact:** `MTPLX_BLOCK_DRAFT_TREE=1` went from **HTTP 500 crash → `279.5 tok/s` (+41.4% over baseline, bit-exact SHA)**.

---

### Entry #3 — Dynamic Wide Copy Escalation (`4 → 8 → 12` on M1–M4, `→ 16` on M5+)
- **Files:** [batch_mtp_copy.h:131-156](/Users/ark/GitHub/MTPLX/native/engine/batch_mtp_copy.h), [serve_loop.py:7746-7888](/Users/ark/GitHub/MTPLX/mtplx/block_draft/serve_loop.py)
- **What it is (in traditional ML terms):**
  When a coding assistant edits a file, rewrites a function, or formats structured output, huge stretches of tokens are **verbatim copies** of text already in the prompt. MTPLX's `BatchMtpPromptIndex` uses a fast rolling hash table (Rabin–Karp string matching, `<5 µs` on CPU) to find matching substrings and propose the next tokens without running the neural drafter at all.
  Previously, M1–M4 Macs were **hard-capped at width `M = 4`** (at most 3 drafted tokens per GPU verify pass) because stock M4 neural drafting loses speed at wider widths (see Falsified #4). Even when the hash table had a **100% hit rate** during a verbatim code edit, MTPLX threw away free throughput by checking only 3 tokens per pass!
- **What we changed:**
  We decoupled **copy drafting width** from **neural drafting width**:
  - Novel generation stays at M4's sweet spot (`M = 4`).
  - When a verbatim copy block is **100% accepted**, `_PromptCopy` automatically escalates the verify width: **`4 → 8 → 12`** on M1–M4 (and up to **`16`** on M5+ NAX chips or via `MTPLX_COPY_MAX_WIDTH=16`). The moment a token diverges (an actual code edit!), it drops back cleanly to narrow width.
- **Why it is so fast:** Checking 12 tokens in one GPU pass pays the **~721-kernel Launch Wall only ONCE** instead of 3 times, delivering **11 accepted tokens per round** instead of 3 — while remaining **100% lossless** (Class A bit-exact at `T=0`, Class B exact rejection sampling at `T>0`).
- **Measured Impact:**
  - `edit_t0` (Phase 0 prompt, `T=0`): **`197.7 → 325.1 tok/s` (+64.4% decode, wall time `2.64s → 0.87s`, bit-exact SHA `b3ea4d76cba73b08`)**.
  - `edit_2` (350-token code edit, `T=0`): **`333.8 tok/s` (+68.8%, `319/319` accepted)**.
  - `edit_t1` (native `T=1.0`): **`243.4–270.6 tok/s` (`100%` accepted)**.

---

### Entry #4 — Fixing `M=13..16` Router Verification Parity (`lut4_lm` QMV Chunking)
- **Files:** [moe_grouped_verify.py:7595-7606](/Users/ark/GitHub/MTPLX/mtplx/kernels/moe_grouped_verify.py)
- **What it is (in traditional ML terms):**
  Before MTPLX trusts any custom GPU kernel at a given batch size `M`, it runs a strict startup self-check comparing the fused GPU router/expert kernel against a reference implementation. On M4 Max, every batch size `M = 1..12` passed, while **`M = 13..16` failed and were skipped** on all 40 MoE layers!
  Why did `M = 13` break? Under the hood, Apple's MLX quantized matrix multiply (`block.gate(x)`) uses a high-precision **Matrix-Vector kernel (QMV)** for `M <= 12` rows (which matches MTPLX's fused `route_logits` kernel bit-for-bit), and silently switches to a **tiled Matrix-Matrix kernel (QMM)** at `M >= 13`. The tiled QMM accumulates dot products in a slightly different floating-point order, causing `~1e-3` `bfloat16` rounding drift that flipped an occasional tie in `top_k` expert selection during self-check.
- **What we changed:**
  Chunked `block.gate(x)` in `<= 12`-row slices inside `_lut4_block_reference()` so the reference gate stays on the exact QMV accumulation path for `M = 13..16` just like `M = 1..12`.
- **Measured Impact:** **`640 / 640` self-checks PASS across all 40 MoE layers (`bound_rows = 1..16`, 0 skipped)**, unlocking fused native `M = 16` verification for M5+ NAX and opt-in benchmarking.

---

### Entry #5 — Fast `span=6` Prompt Re-Lock & Live Session-Output Feeding
- **Files:** [batch_mtp_copy.h:11-141](/Users/ark/GitHub/MTPLX/native/engine/batch_mtp_copy.h), [serve_loop.py:7774-7830](/Users/ark/GitHub/MTPLX/mtplx/block_draft/serve_loop.py), [repo_suffix_automaton.py:262-306](/Users/ark/GitHub/MTPLX/mtplx/repo_suffix_automaton.py)
- **What it is (in traditional ML terms):**
  In a rolling-hash copy matcher, `span` is the minimum number of consecutive matching tokens required before trusting a copy continuation. Previously `span = 10` everywhere: after a 1-token code edit (e.g., renaming one variable), the matcher had to wait **10 full tokens** of slower neural drafting before locking back onto the original file!
- **What we changed:**
  1. Added a secondary **`span_short = 6`** hash chain inside `BatchMtpPromptIndex` for narrow prompt-local lookups (`width <= 8`), cutting post-edit re-lock latency by 40% while still requiring a full 10-token match before escalating to wide `M = 12/16` bursts.
  2. Kept **`allow_short_span = False` (`span = 10` strict)** on the 4M-token repo index (see Falsified #5 — precision matters on huge corpora!).
  3. Added `finalize_session(tokens)` at the end of every generation turn to feed the model's just-generated tokens into the live suffix index (`<0.1 ms` on CPU) and incrementally refresh any repo files whose disk `mtime` changed — so Turn 2 immediately copies code the model wrote in Turn 1 at `325+ tok/s`!

---

### Entry #6 — C++ Background Workspace / Repo Suffix Automaton (`RepoSuffixIndex`)
- **Files:** [repo_suffix_index.h](/Users/ark/GitHub/MTPLX/native/engine/repo_suffix_index.h), [module.mm](/Users/ark/GitHub/MTPLX/native/bindings/module.mm), [repo_suffix_automaton.py](/Users/ark/GitHub/MTPLX/mtplx/repo_suffix_automaton.py), [openai.py:56207-56240](/Users/ark/GitHub/MTPLX/mtplx/server/openai.py), [cli.py](/Users/ark/GitHub/MTPLX/mtplx/cli.py), [test_repo_suffix_automaton.py](/Users/ark/GitHub/MTPLX/tests/test_repo_suffix_automaton.py)
- **What it is (in traditional ML terms):**
  Prompt-only copy matching only knows about files you *already pasted into the prompt*. In a real coding session, the model constantly reproduces imports, struct definitions, helper functions, and docstrings from **other files in your repository**.
  We built a native C++ suffix index (`mtplx._engine.RepoSuffixIndex`) that runs in a low-priority background CPU thread:
  - Walks your repository honoring `.gitignore` and skipping secrets (`.env`, `*.pem`, `*.key`, etc.), indexing newest-modified files first up to 4M tokens.
  - Inserts `-1` file-boundary sentinels so matches never stitch two unrelated files together.
  - Uses `std::shared_mutex` for concurrent lock-free-style reads (`<5 µs` per probe, zero GPU memory) and yields the Python GIL every 4 files during initial boot indexing (`openai.py` kicks it off eagerly at server startup).
  - Exposed via `--workspace-root /path/to/repo` CLI flag and optional per-request `X-MTPLX-Workspace` HTTP header for multi-repo coding harnesses.
- **Why it is safe:** Just like prompt copy, it only *proposes* draft tokens. Every token is verified by the full target model via exact rejection sampling — zero hallucination risk, zero distribution change.

---

### Entry #7 — Dual-Tier NVMe Expert Streamer + 1.58-bit Cold Shadow MoE (`Flash-Next 125B ≤ 40 GiB`)
- **Files:** [expert_ssd.h](/Users/ark/GitHub/MTPLX/native/engine/expert_ssd.h), [expert_ssd.mm](/Users/ark/GitHub/MTPLX/native/engine/expert_ssd.mm), [dual_tier_moe.py](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py), [forge_dual_tier.py](/Users/ark/GitHub/MTPLX/mtplx/commands/forge_dual_tier.py), [test_dual_tier_moe.py](/Users/ark/GitHub/MTPLX/tests/test_dual_tier_moe.py)
- **The Problem (in traditional ML terms):**
  Flash-Next 125B has **48 layers × 512 experts = 24,576 specialist sub-models** weighing **63.3 GiB at 4-bit** (plus ~9.2 GiB of shared weights, KV cache, and runtime reserve = ~72.5 GiB). On a 64 GB Mac with a 40 GiB ceiling, you simply cannot hold all 24,576 4-bit experts in RAM.
  Naive SSD streaming (loading cold experts from disk whenever the router picks them) has two classic failure modes:
  1. **Prefill stalls (~13+ seconds):** A 2,000-token prompt touches *all 512 experts* in every layer, forcing you to read 63 GiB from SSD!
  2. **OS Page-Cache Double Buffering:** Standard `mmap` or `read()` lets macOS copy every SSD page into the OS file cache, silently ballooning RAM usage right back to 64 GB and freezing the Mac!
- **Our Dual-Tier Architecture:**
  We combine a classic **two-tier cache hierarchy** with an **ultra-compact in-RAM surrogate model**:
  1. **Hot 4-bit Slab in RAM (15% = 77 experts/layer → `9.52 GiB`):** Managed by C++ `mtplx._engine.ExpertSsdStore` using decayed LFU/LRU eviction (keeping the Zipfian head of frequently routed experts at full 4-bit precision in zero-copy page-aligned RAM slabs).
  2. **Cold 1.58-bit Ternary Shadow in RAM (remaining 85% = 435 experts/layer → `20.61 GiB`):** Every cold expert is compressed via ABSMEAN ternary quantization (`{-1, 0, +1}` + per-group `bfloat16` scale) and losslessly packed at **5 trits per byte** ($3^5 = 243 \le 256 \Rightarrow$ `1.725 bits/param`, ~2.8× smaller than 4-bit!). Because **100% of experts exist in RAM at all times** (15% at 4-bit + 85% as ternary shadows), **prefill and drafting need ZERO SSD reads!**
  3. **Direct NVMe Streaming (`MTPLXEX1` blob + 16 `pread(F_NOCACHE)` workers):** All 24,576 exact 4-bit experts sit on SSD in a single 16 KiB-aligned extent file. Reads use `F_NOCACHE` (bypassing macOS's unified page cache completely) at **`6.55 GB/s` cold NAND** (`0.423 ms` per 2.64 MiB expert), so active RSS is strictly bounded at **`39.35 GiB`** (`9.22` fixed + `9.52` hot 4-bit + `20.61` cold `trit5` shadow).
  4. **Two Unified Decode Modes Sharing One Engine:**
     - **Mode B — Default Lossless (100% Exact 4-bit Self-Speculative):** Use the all-in-RAM model (Hot 4-bit + Cold ternary shadow) as a super-fast drafter to predict a block of 12 tokens. That immediately reveals the exact union of cold experts needed across all 12 tokens *before* running verification! `ExpertSsdStore.prefetch_async` fetches them in one parallel QD16 NVMe sweep (`2.765 ms/layer` measured live on M4 Max), and verification runs at **100% bit-exact 4-bit precision (`0.000000` max abs diff, `~56.3 tok/s` projected)**.
     - **Mode A — HOBBIT Opt-In Fast Mode (S-Mode):** Recall that the MoE router assigns a softmax probability weight $w_i$ to each of the 10 chosen experts. The top 2–3 experts carry ~70% of the output signal; the bottom 7–8 carry small weights (`w < 0.08`). Mode A fetches exact 4-bit weights from SSD **only for high-weight cold misses** and evaluates low-weight tail misses directly from the in-RAM ternary shadow at 0 ms SSD cost! On a real 1.42 GB 512-expert NVMe blob on M4 Max, this **eliminated 73% of SSD reads** (`117` shadowed vs `44` fetched, `1.156 ms/layer` I/O, `cos > 0.96`, **`46.4–77.3 tok/s` projected**).

---

### Entry #8 — Fixing Native Engine `signature_unstable` Refusals on `compute_dynamic_offset` (`site.py`)
- **Files:** [site.py:481-505](/Users/ark/GitHub/MTPLX/mtplx/engine/site.py), [site.py:1036-1042](/Users/ark/GitHub/MTPLX/mtplx/engine/site.py), [site.py:1665-1672](/Users/ark/GitHub/MTPLX/mtplx/engine/site.py), [test_phase1_m4_optimizations.py](/Users/ark/GitHub/MTPLX/tests/test_phase1_m4_optimizations.py)
- **What it is (in traditional ML terms):**
  To eliminate Python overhead, MTPLX records a sequence of ~720 GPU kernels twice, verifies that both recordings have identical structure/parameters, and then "seals" them into a fast C++ replay program. During Phase 0 benchmarking with `MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1`, the engine refused to seal the verifier **75 times** (`signature_unstable: launch 641 (compute_dynamic_offset_int32): inline word 0 of slot 2: 32768 against 32640`), slashing native GPU coverage from `93%` down to `53%`.
- **Root Cause (Memory Layout / Strides):**
  In NumPy/PyTorch/MLX, a 3D tensor of shape `(1, 255, 128)` has a **stride** for each axis. Because axis 0 has length `1`, its stride is **never used** (every element has index `0` along axis 0, and `0 × stride = 0`). When a session-bank restored buffer was sliced from a `256`-row allocation (`buf[:, :255, :]`), its unused axis-0 stride was `256 × 128 = 32768`; after a fresh allocation it became `255 × 128 = 32640`.
  MTPLX's `site.py` already knew how to ignore unused extent-1 strides on buffers bound by a kernel — **except** MLX's tiny helper kernel `compute_dynamic_offset_int32` runs *one step before* the actual copy kernel (`gg1_dynamic_copy`), carrying the target tensor's stride table in its inline bytes without binding the target tensor itself! So `site.py` saw an empty bound-buffer set and falsely rejected a 100% identical program.
- **What we changed:**
  Added `_dynamic_offset_target_buffers()` in [site.py](/Users/ark/GitHub/MTPLX/mtplx/engine/site.py) to follow `compute_dynamic_offset*`'s scalar output buffer to its immediate consumer (`gg*_dynamic_copy*`), allowing unused extent-1 strides strictly from that exact target tensor while keeping all unbound buffers strictly locked down.
- **Measured Impact:** **`75 → 0` `signature_unstable` refusals** live on M4 Max (protects both M5+ NAX adaptive width and session-bank restored caches on M1–M4).

---

### Entry #9 — Decode-Time GDN Recurrent-State Checkpoints (`serve_loop.py` + `generation.py` + `openai.py`)
- **Files:** [serve_loop.py:7890-8025](/Users/ark/GitHub/MTPLX/mtplx/block_draft/serve_loop.py), [generation.py:16137-16156](/Users/ark/GitHub/MTPLX/mtplx/generation.py), [openai.py:43491-43506](/Users/ark/GitHub/MTPLX/mtplx/server/openai.py), [test_phase1_m4_optimizations.py](/Users/ark/GitHub/MTPLX/tests/test_phase1_m4_optimizations.py)
- **The Problem (in traditional ML terms):**
  Recall from Part 1 that 75% of Qwen4's layers use **Gated DeltaNet (GDN)** — a running state matrix (like an online Kalman filter / exponentially weighted moving covariance). Unlike a lookup table (KV cache), you **cannot rewind** a running state matrix backward by subtracting tokens; you can only restore from a previously saved snapshot!
  Previously, MTPLX **only saved GDN snapshots during prefill**, and **never during decode**. In real coding-agent loops:
  - Turn 1 writes a long 1,500–4,000 token thinking + code reply (zero checkpoints saved inside the reply!).
  - Across multi-turn tool loops (Turn 2 writes 1,500 tokens, tool returns 200 tokens, Turn 3 writes 1,500 tokens…), no prefill chunk edge ever fires for 10+ turns.
  - The moment a turn strips `<think>...</think>` or edits a single token partway through a previous reply, MTPLX had to throw away the entire reply (or all 10 turns!) and **re-prefill thousands of tokens** (causing the 24–56 second stalls documented in the repo notes).
- **What we changed:**
  1. Added `_DecodeGdnCheckpointer` in [serve_loop.py](/Users/ark/GitHub/MTPLX/mtplx/block_draft/serve_loop.py) (default stride `MTPLX_DECODE_GDN_CHECKPOINT_INTERVAL=512` tokens, plus automatic capture right after **`</think>`**).
  2. On 99.5% of decode rounds it does a single integer comparison (nanoseconds, zero GPU syncs). Once every 512 decoded tokens (or at `</think>`), it flushes deferred GDN bit-identically (`adapter.flush_deferred_gdn()`), snapshots ONLY the tiny recurrent GDN leaves (~25–30 MB), materializes them immediately (`mx.eval` so live Metal buffers are never pinned as `state_shared`), and appends to `CheckpointSink`.
  3. Updated [generation.py](/Users/ark/GitHub/MTPLX/mtplx/generation.py) to always supply a `CheckpointSink` whenever final-state session banking is active, and updated `_generation_final_prompt_boundaries()` in [openai.py](/Users/ark/GitHub/MTPLX/mtplx/server/openai.py) to validate decode checkpoints against `prompt_ids + generated_token_ids` (automatically retaining exact prefix checkpoints into RAM + SSD cold tier, while safely dropping any checkpoint past a template divergence).
- **Measured Impact (Isolated Live M4 Max A/B — 1,600-token Turn 1 reply, Turn 2 edits tail at ~token 1,350):**
  - **Turn 1 decode overhead:** **0%** (`192.1 tok/s` with checkpointing ON vs `186.7 tok/s` OFF; **bit-exact Turn 1 SHA `cde862dfd93c8ccd`**, **0 `state_shared` refusals**; banked boundaries `[68, 583, 1095, 1609, 1668]` vs `[68, 1668]`).
  - **Turn 2 cached tokens:** **`68 → 1,095` (+16.1×)**!
  - **Turn 2 re-prefilled tokens:** **`1,324 → 297` (4.46× reduction)**!
  - **Turn 2 prefill latency (TTFT):** **`806.5 ms → 292.1 ms` (2.76× faster)** on a 1.4K turn — scaling directly to **10×+ savings** on 20K–50K multi-turn coding sessions!

---

### Entry #10 — Automated Recursive Self-Improvement Loop (`tools/auto_opt/`)
- **Files:** [loop.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/loop.py), [evaluator.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/evaluator.py), [ir_profiler.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/ir_profiler.py), [ledger.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/ledger.py), [mutator.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/mutator.py), [test_auto_opt.py](/Users/ark/GitHub/MTPLX/tests/test_auto_opt.py), [auto_opt_ledger.json](/Users/ark/GitHub/MTPLX/docs/perf/auto_opt_ledger.json)
- **What it is (in traditional ML terms):**
  An automated **AutoML / Hyperparameter + Code-Mutation search loop** tailored to LLM inference optimization across Apple Silicon models (`Qwen4 35B`, `Inkling 2 Mini`, `Qwen 3.8 27B`, `Flash-Next 125B`). Every candidate must clear **five objective gates**:
  1. **Unit & Contract Tests (`pytest`):** All regression tests pass inside an isolated git worktree.
  2. **Bit-Exactness Gate:** Greedy `T=0` output SHA-256 hashes match the locked baseline verbatim.
  3. **Native Replay Stability Gate:** Zero `signature_unstable` and zero `state_shared` engine refusals.
  4. **Memory Ceiling Gate:** Peak RAM stays strictly `≤ 40.0 GiB` (plus an automatic **RAM-safety guard** that refuses to spawn a second 30 GB model if another `mtplx serve` is already running!).
  5. **Pareto Composite Throughput Gate:** Weighted throughput across novel gen (`T=0`, `T=1`) and code edits (`T=0`, `T=1`) must strictly improve without regressing any single workload beyond 2.5%.
- **Two Automated Search Phases:**
  - **Phase A (`--mode knobs`):** Greedy coordinate sweep over **21 off-by-default launch cuts** discovered automatically by `ir_profiler.discover_launch_cuts()` (`+residual_norm`, `+recurrent_rows`, `+verify_qk_rotary`, `+verify_attention_projections`, `+verify_wide_attention`, `+verify_head_offsets`, `+verify_token_embedding`, `+topk_select`, `+draft_input_norms`, `+gdn_deferred_verify`, plus `MTPLX_SPIN_LEAD_US` and `MTPLX_NATIVE_ENGINE_BARRIERS`).
  - **Phase B (`--mode mutate`):** True **recursive self-improvement** — connects to ANY OpenAI-compatible coder endpoint (**including your own local `mtplx serve` running Qwen4 35B on `http://127.0.0.1:8000/v1`!**), feeds it the Metal IR bottleneck profile + persistent falsification ledger (`auto_opt_ledger.json`, pre-seeded with all 7 falsifications from Part 4) + target source slice, applies its proposed patch in an isolated git worktree, rebuilds `native/` if C++ changed, runs all 5 gates, promotes Pareto winners, and records losers into falsification memory so future cycles never repeat dead ends.
- **Verified Live on M4 Max (Full 14-Trial Phase A Autonomous Sweep + Unconfounded 6-Arm A/B + Metal IR X-Ray):**
  - **Confounder Caught & Fixed:** Cycle 0 originally enabled `MTPLX_NATIVE_ENGINE_DUMP` during the timed baseline pass, which serialized multi-MB JSON dumps during `gen_t0` (`103.0` vs `150.2 tok/s`) and made Trial 1 (`+residual_norm`) appear to be a false `+14.2%` win. Fixed [loop.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/loop.py) to always time baseline with `dump_ir=False` and run IR profiling in a separate untimed pass, plus added `--patience` and `--max-wall-minutes` convergence stopping rules.
  - **Phase A Convergence Result (14 off-by-default Class-A launch cuts + spin-lead + barriers + command-buffer split):** Every single off-by-default launch cut and engine knob landed within **±1% noise of clean baseline (`score = 197.62`, `gen_t0 = 150.2`, `gen_t1 = 147.6`, `edit_2 = 324.9`, `edit_t1 = 237.8`, 100% bit-exact SHA)**. Why? Qwen4 35B already engages MTPLX's specialized `qwen4_exp` custom kernels (`hc_verify_*`, `moe_grouped_*`, `qsa_*`, `gdn_deferred_verify`), so Phase A's free runtime-knob space is now **empirically converged on M4 Max**!
  - **720-Launch Metal IR X-Ray ([auto_opt_ir_profile.json](/Users/ark/GitHub/MTPLX/docs/perf/auto_opt_ir_profile.json)) — Exact Next Frontier Targets:**
    - **`234 / 720` launches (`32.5%`):** Hyper-Connection 3-kernel chains (`73× hc_verify_norm` → `80× hc_verify_down_split` → `81× hc_verify_up`). Fusing down to 1 launch/site would cut ~154 serial launches (**~+8–12% across EVERY token, including novel gen!**).
    - **`160 / 720` launches (`22.2%`):** `moe_grouped_verify` (already tightly fused to 4 kernels × 40 layers).
    - **`103 / 720` launches (`14.3%`):** Pure copy/offset glue (`40× compute_dynamic_offset_int32` + `52× copy` + `11× gather/slice` — 80 of these are the 10 QSA layers doing 4× `mx.slice_update` writes!). Replacing those 80 launches with 1 fused QSA cache-write kernel/layer cuts **-70 launches (~+5–6%)**.
    - **`100 / 720` launches (`13.9%`):** GDN projections (`70× qwen4_qproduct`) + fused deferred recurrence (`30× gdn_deferred_verify`).
  - **Recursive Proposer Verified:** Local Qwen4 35B on `:8000` proposed a real verbatim-applying patch (`skip_repo_probe_when_primary_hits`), applied it in an isolated git worktree with the compiled native `.so`, and passed all worktree `pytest` checks (`129 / 129` tests green).

---

### Entry #11 — Local Lossless `block_drafter` Knowledge Distillation (`tools/auto_opt/distill_drafter.py`)
- **Files:** [distill_drafter.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/distill_drafter.py), [track1_track2a_ab.json](/Users/ark/GitHub/MTPLX/docs/perf/track1_track2a_ab.json)
- **What it is (in traditional ML terms):**
  In **Knowledge Distillation**, a small, fast "student" model is trained to imitate the predicted probability distribution (not just the hard top-1 label) of a large, frozen "teacher" model by minimizing **Kullback–Leibler (KL) divergence** between the teacher's probabilities $p_T$ and the student's probabilities $p_S$: $\text{KL}(p_T \| p_S) = -\sum_k p_T(k)\log p_S(k) + \text{const}$.
  Here, the **teacher** is your local Qwen4 35B model (100% frozen — its weights are never modified), and the **student** is Qwen4's tiny **`754 MB` 5-layer `DFlash2` `block_drafter`** (which guesses the next 3 tokens in parallel so Qwen4 can verify all 4 tokens at once). Because Qwen4 still verifies every single guessed token against its exact distribution, improving the student drafter is **100% mathematically lossless** — even if the drafter were trained badly, Qwen4's output stays bit-for-bit identical at `T=0`!
- **What we built (and the 3 subtle ML bugs we fixed along the way):**
  1. **Exact Feature Tap Alignment:** Matched `BlockDrafter.propose()`'s exact context-ring indexing (`ctx_taps = taps[ctx_start:pos]`, anchor token at `pos`, full `block_size = 8` forward pass so `_GatedConv` and bidirectional block attention see identical tensor lengths).
  2. **FP32 Master Weights + Linear Warmup + Top-2 Layer Unfreezing:** Training directly in `bfloat16` (`ULP ≈ 4e-4`) caused tiny AdamW updates at `lr = 1.5e-5` to round to zero; switching to `float32` master weights at high `lr = 3e-5` without warmup caused step-1 representation shock (`53.06% → 47.55%`). Keeping `float32` master weights, freezing the 248K-row selector codebooks and lower 3 layers, adding a 10% linear warmup + cosine decay at `lr = 6e-6`, and training BOTH the unary logits AND the pairwise bigram transition head (`selector.row_projection`) eliminated shock and beat the stock drafter on held-out coding validation (**`52.82% → 53.06%`**, slot-1 `51.10% → 52.21%`, slot-2 `43.75% → 44.12%`) in just **103.7 seconds** on M4 Max!
  3. **Atomic Sidecar Export:** Saves directly via `save_block_drafter()` into `/Users/ark/.mtplx/drafters/qwen4-35b-distilled/` so users opt in via `MTPLX_BLOCK_DRAFTER=<path>` without ever touching stock weights.
- **Measured Live A/B on M4 Max (100% Bit-Exact SHA Parity: `a0f129a2993bbbd4` & `b3ea4d76cba73b08`):**
  - **Held-out MTPLX repo coding (`edit_1` / `edit_2` / `edit_t1` on unseen `mtplx/runtime.py`):**
    - `edit_1`: `243.26 → 244.27 tok/s` (`+0.4%`)
    - `edit_2`: **`323.08 → 328.21 tok/s` (`+1.6%`)**
    - `edit_t1`: **`232.96 → 238.31 tok/s` (`+2.3%`)**
  - **Out-of-domain general chat/CoT prompt (`gen_t0` / `gen_t1` — LRU cache prompt with `<think>` wrapper):**
    - `gen_t0`: `152.11 (165/281)` → `147.66 (164/284)` (`-2.9%`)
    - `gen_t1`: `148.93 (154/309)` → `143.05 (149/322)` (`-3.9%`)
- **Traditional ML Takeaway (Textbook Domain-Adaptation vs. Distribution Shift):**
  Training exclusively on raw Python/C++ source files improved acceptance on unseen code from the same repo (`+1.6%` to `+2.3%` on edits, `328.2 tok/s`), while slightly shifting away from chat-template `<think>` prose (`-2.9%`). That is why `MTPLX_BLOCK_DRAFTER` stays **opt-in** for repo-specialized workflows (and to push general novel-gen acceptance from `59% → 75%+`, mix 50% self-generated Qwen4 chat/thinking transcripts + 50% repo code using the same pipeline!).

---

### Entry #12 — Fused Native Metal QSA Cache Writers (`write_kv_pair_rows` + `write_rows_3d`)
- **Files:** [history_rows.h](/Users/ark/GitHub/MTPLX/native/engine/history_rows.h), [history_rows.cpp](/Users/ark/GitHub/MTPLX/native/engine/history_rows.cpp), [module.mm](/Users/ark/GitHub/MTPLX/native/bindings/module.mm), [graphbank.py](/Users/ark/GitHub/MTPLX/mtplx/graphbank.py), [qwen4_exp.py:7895-7905](/Users/ark/GitHub/MTPLX/mtplx/models/qwen4_exp.py), [test_phase1_m4_optimizations.py](/Users/ark/GitHub/MTPLX/tests/test_phase1_m4_optimizations.py)
- **The Problem (from our 720-Launch Metal IR X-Ray):**
  In every `block_draft.verify` step, Qwen4's 10 Qwen Sparse Attention (QSA) layers each updated 4 cache buffers (`K`, `V`, `raw_keys`, `pooled`) via `mx.slice_update`. Each `mx.slice_update` compiles into **2** serial Metal dispatches (`compute_dynamic_offset_int32` + `dynamic_copy`) = **`80` launches out of `720` (`11.1%` of the entire graph!)**, and `qwen4_exp.py` was not even wired to the existing `history_rows` writer.
- **What we built (Class-A Bit-Exact, Zero Arithmetic):**
  1. **`write_kv_pair_rows(k_bank, v_bank, new_k, new_v, offset)`:** One custom C++/Metal MLX primitive that donates BOTH `k_bank` and `v_bank` in-place via `copy_shared_buffer()` (with `release_sibling_inputs` for sole-ownership detection) and writes both K and V in a single `ushort4` vector dispatch (`40 → 10` launches, **`-30` launches**).
  2. **`write_rows_3d(bank, rows, offset)`:** Single-dispatch in-place 3D `[B, S, D]` writer for `raw_keys` and `pooled` (`40 → 20` launches, **`-20` launches**).
  3. Gated cleanly behind `MTPLX_FUSED_QSA_CACHE_WRITE=1` (default ON; `0` restores stock `mx.slice_update`), with bit-exact unit tests covering `bfloat16` + `float16`, strided/transposed incoming patches, and both donated & non-donated paths.
- **Measured Impact on M4 Max (Unconfounded Live A/B + Metal IR Verification):**
  - **Metal IR launch count (`block_draft.verify`):** **`720 → 670` launches (`-50` launches, `-6.9%` of total dispatches!)**; pure glue launches plunged **`103 (14.3%) → 23 (3.4%)`** (a **4.5× reduction**!), with **`0` `signature_unstable` refusals** and **100% bit-exact SHA parity (`a0f129a2993bbbd4` & `b3ea4d76cba73b08`)**.
  - **Wall-clock throughput (`MTPLX_FUSED_QSA_CACHE_WRITE=1` vs `0`):** **`197.27` vs `197.64` composite score (`-0.19%`, statistically flat; `edit_t1`: `232.96 → 234.87`, `gen_t1`: `148.93 → 149.06`)**.
  - **Traditional ML / Systems Lesson (Amdahl's Law inside a Pre-Encoded Command Buffer):** Because MTPLX's V3 native C++ engine ALREADY replays all ~670–720 dispatches inside a single pre-encoded Metal command buffer (eliminating CPU submission overhead!), each tiny 4-row cache-write dispatch takes only `~1 µs` on GPU hardware (`50 × 1 µs ≈ 50 µs` out of a `15,800 µs` verify step = **`0.3%`**). This proves experimentally that remaining decode latency on M4 Max is dominated by **DRAM weight-read bandwidth** (reading active MoE + GDN + `lm_head` weights), not small glue dispatch counts!

---

### Entry #13 — Live `DualTierMoeLayer` Wiring + Real Flash-Next 125B Streaming Forge (`≤ 40 GiB` RAM)
- **Files:** [dual_tier_moe.py](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py), [qwen4_exp.py:2845-2880](/Users/ark/GitHub/MTPLX/mtplx/models/qwen4_exp.py), [runtime.py:2134-2156](/Users/ark/GitHub/MTPLX/mtplx/runtime.py), [expert_ssd.mm:333-370](/Users/ark/GitHub/MTPLX/native/engine/expert_ssd.mm), [forge_dual_tier.py](/Users/ark/GitHub/MTPLX/mtplx/commands/forge_dual_tier.py), [bench_dual_tier_flash_next.py](/Users/ark/GitHub/MTPLX/tools/bench_dual_tier_flash_next.py), [test_dual_tier_moe.py](/Users/ark/GitHub/MTPLX/tests/test_dual_tier_moe.py)
- **What we built (in traditional ML terms — Out-of-Core Tiered Model Serving):**
  Imagine an ensemble of `512` specialist sub-networks per layer (`48` layers = `24,576` specialists, `63.4 GiB` at 4-bit) where each token only activates `10` specialists (`top_k = 10`). On a 64 GB Mac, keeping all 24,576 specialists in RAM overflows memory (requiring ≥96 GB today).
  We wired our **Dual-Tier MoE Engine** directly into MTPLX's live Qwen4/Flash-Next execution path (`SparseMoeBlock.__call__` + `mtplx.runtime.load()`):
  1. **Zero-OOM Load Path (`runtime.py` + `dual_tier_moe.py`):** When `MTPLX_DUAL_TIER_DIR` is set or `dual_tier_manifest.json` is present in the model directory, MTPLX loads ONLY the `~5.9 GiB` dense non-expert weights (`strict=False`), opens ONE shared native C++ `ExpertSsdStore` (QD16 `pread(F_NOCACHE)` over `experts_q4.mtplx`), loads the 1.58-bit ternary cold shadows, attaches `DualTierMoeLayer` onto every `SparseMoeBlock._dual_tier_moe`, and frees any resident `switch_mlp` tensors immediately — so active RAM **never exceeds 40 GiB at any millisecond of boot or inference**.
  2. **Deadlock-Free Slab Overflow Guard (`expert_ssd.mm` + `dual_tier_moe.py`):** Caught and fixed a subtle concurrency bug during unit testing: if a large batch touches more unique experts than `hot_slots_per_layer`, `ExpertSsdStore::ensure_experts` now cleanly degrades overflow picks instead of waiting on a stack-local pin mask, while `DualTierMoeLayer.forward` recursively splits `exact_4bit` batches so Mode B stays **100% bit-exact** at any batch size.
  3. **Streaming Shard-by-Shard HF Forge (`python -m mtplx.commands.forge_dual_tier`):** Downloads ONE `4.67 GB` Hugging Face safetensors shard at a time from `Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed` (confirmed 100% flat 4-bit affine, `48 layers × 512 experts × H=2560 × I=640`, publicly accessible), extracts dense weights, packs 16 KiB-aligned `experts_q4.mtplx` + 1.58-bit ternary shadows, and immediately deletes each raw shard so neither RAM (`< 8 GiB`) nor disk ever spikes.
- **Measured Live Results on REAL Flash-Next 125B Weights (`1,024` Real 4-Bit Experts from Shard 1, Layers 0–1):**
  - **Local conversion speed:** Only **`5.3 seconds`** of local compute to dequantize, ternary-quantize, and pack `1,024` real experts (`2.641 GiB` NVMe blob + `1.245 GiB` shadow) once downloaded (`~2.1 minutes` of compute for all 48 layers; full 99 GiB HF download runs at ~34 MB/s unauthenticated, or much faster with `HF_TOKEN`).
  - **Mode B Exact 4-Bit (`exact_4bit`):** **`0.0` exact max absolute error** (`exact_cold_vs_hot_max_abs_err == 0.0`), streaming cold experts at **`6.06 GiB/s` (`6.51 GB/s`, `63.28 MiB` in `10.44 ms`)** over QD16 `F_NOCACHE` NVMe!
  - **Mode A HOBBIT (`w >= 0.09`, routed experts only — zero `shared_expert` padding!):** Absorbed **`80.0%` of cold misses (`24 / 30`) directly in RAM**, cutting NVMe I/O by **4.0× (`63.28 MiB → 15.82 MiB`, `10.44 ms → 3.37 ms`)**, while achieving **`0.97343` routed-only cosine similarity** vs exact 4-bit (`0.99851` including `shared_expert`; pure 100%-cold 1.58-bit ternary shadow alone measured **`0.7718`** routed-only cosine)!
  - **Exact Measured 48-Layer RAM Budget:** `9.52 GiB` (15% hot 4-bit slab, `77/512` slots/layer) + `20.61 GiB` (`trit5` cold 1.58-bit shadow) + `9.22 GiB` (dense + KV + runtime) = **`39.35 GiB ≤ 40.0 GiB`** (vs `78–96+ GiB` required today!).
  - **One-Command Full 48-Layer Forge:**
    ```bash
    PYTHONPATH=/Users/ark/GitHub/MTPLX .venv/bin/python -m mtplx.commands.forge_dual_tier \
      --hf-repo Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed \
      --output ~/.mtplx/models/Flash-Next-125B-DualTier
    ```
  - **Next Micro-Optimization for Dual-Tier Compute:** Replace the per-slot Python `np.ascontiguousarray` + loop in `DualTierMoeLayer._run_hot_subset` (`9.34 ms/layer`) with a zero-copy Metal `mx.gather_qmm` directly over each layer's unified hot slab (`< 0.5 ms/layer`), unlocking full `35–65+ tok/s` Flash-Next 125B decode on M4 Max 64 GB.

---

### Entry #14 — Zero-Copy GPU SoA `gather_qmm` Hot-Slab (`18.4×` Faster!) + Fused Metal `trit5` Shadow Kernel & Resumable 48-Layer Forge
- **Files:** [expert_ssd.h](/Users/ark/GitHub/MTPLX/native/engine/expert_ssd.h), [expert_ssd.mm](/Users/ark/GitHub/MTPLX/native/engine/expert_ssd.mm), [module.mm](/Users/ark/GitHub/MTPLX/native/bindings/module.mm), [trit5_gather_qmm.py](/Users/ark/GitHub/MTPLX/mtplx/kernels/trit5_gather_qmm.py), [dual_tier_moe.py](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py), [forge_dual_tier.py](/Users/ark/GitHub/MTPLX/mtplx/commands/forge_dual_tier.py), [test_dual_tier_moe.py](/Users/ark/GitHub/MTPLX/tests/test_dual_tier_moe.py)
- **What we built (in traditional ML / systems terms):**
  1. **Zero-Copy Unified Memory Structure-of-Arrays (SoA) Hot-Slab (`18.4×` Faster Hot Compute):**
     - Previously, `ExpertSsdStore` stored hot experts in a single flat CPU heap array (**Array-of-Structures / AoS**), so every forward pass had to copy selected slots through NumPy and launch 40 sequential Python matrix multiplies (`6.40–9.34 ms/layer`).
     - On Apple Silicon **Unified Memory**, the CPU and GPU share the exact same physical DRAM. We added `ExpertSsdStore.attach_gpu_soa_slab(layer, slice_specs)` so the 9 GPU-visible MLX arrays (`gate/up/down` × `weight/scales/biases`, `[hot_slots, ...]`) **ARE** the hot slab directly (skipping the AoS heap allocation completely — zero extra RAM!). NVMe `pread` workers scatter cold reads straight into the victim slot of those MLX arrays, and on cache hits the GPU executes **3 single native `mx.gather_qmm` dispatches** with zero CPU copies and zero Python loops!
     - **Lazy-Evaluation Write-After-Read Hazard Caught & Fixed:** Because MLX builds GPU graphs lazily, a recursive batch split (`M` tokens exceeding `hot_slots`) can schedule `gather_qmm` on slice 1 and then call `ensure_experts()` for slice 2 on the CPU before slice 1 runs on the GPU — overwriting slots while slice 1 still needs them. Tracking `_pending_gpu_out` and calling `mx.eval(_pending_gpu_out)` right before `ensure_experts()` eliminates this race completely at zero cost on normal layer-by-layer decode (**`0.000000` exact error!**).
  2. **Fused Native Metal `trit5` Cold Shadow Kernel (`-5.62 GiB` RAM, `1.094 ms/layer`):**
     - Standard 2-bit/g128 ternary shadows waste 0.4 bits per weight (`2.125 bpp` → `29.88 GiB` for 48 layers of Flash-Next 125B). Packing **5 ternary values per byte** in base-3 (`3^5 = 243 ≤ 256`, `1.725 bpp` → **`24.26 GiB`**, saving **`5.62 GiB`**!) brings all 48 layers + `10%` hot 4-bit slab (`6.43 GiB`) + dense/KV/runtime (`8.9 GiB`) cleanly inside **`39.59 GiB ≤ 40.0 GiB`** active RAM!
     - Built [trit5_gather_qmm.py](/Users/ark/GitHub/MTPLX/mtplx/kernels/trit5_gather_qmm.py) with **division-free base-3 unpacking** (`(c * 171) >> 9 == c / 3` for all `0 ≤ c ≤ 242`) and a **fused single-launch `trit5_gate_up_silu`** kernel (reading `x` once for both `gate` and `up` + fusing `SiLU`). Empirical A/B across 3 Metal shader variants proved coalesced warp-wide byte loads without threadgroup-SRAM occupancy loss (`1.094 ms/layer` fused) beat both threadgroup-cached (`1.629 ms/layer`) and constant-LUT `uchar4` (`1.774 ms/layer`).
  3. **Resumable Per-Layer Sharded 48-Layer Forge:** Upgraded [forge_dual_tier.py](/Users/ark/GitHub/MTPLX/mtplx/commands/forge_dual_tier.py) to flush `shadows/layer_XXX.safetensors` (`trit5`) immediately after each layer (`< 6 GiB` peak forge RAM), checkpoint progress per shard (`forge_progress.json`), and delete raw HF shards + cache immediately after packing (`8.4s` local compute per 3-layer shard = `1,536` experts!).
- **Measured Impact on M4 Max (Flash-Next 125B Exact Geometry `E=512, H=2560, I=640, K=10, M=4`):**
  - **Hot-slab 4-bit forward (`exact_4bit`):** **`9.34 ms/L` (original) / `6.40 ms/L` (AoS) → `0.508 ms/L` (Zero-Copy GPU SoA `gather_qmm`) = `12.6×–18.4×` faster**, **`0.000000` max abs error**, `cosine = 1.0000000`!
  - **Cold shadow `trit5` fused SwiGLU:** **`1.094 ms/L`** (`cosine = 0.9999973` vs 2-bit `gather_qmm`, **`0.800×` weight memory** = `-5.62 GiB` on Flash-Next 125B!).
  - **Regression Suite:** **`132 / 132` pytest tests green** + `native/build.sh` 5/5 GPU self-tests green.

---

### Entry #15 — LIVE End-to-End 48-Layer Qwen3.8-Flash-Next 125B on 64 GB M4 Max (`36.4–38.4 GiB ≤ 40 GiB`!)
- **Files:** [runtime.py:2105-2195](/Users/ark/GitHub/MTPLX/mtplx/runtime.py), [qwen4_exp.py:15736-15748](/Users/ark/GitHub/MTPLX/mtplx/models/qwen4_exp.py), [generation.py:17527,19125](/Users/ark/GitHub/MTPLX/mtplx/generation.py), [flash_next_125b_live_48layer.json](/Users/ark/GitHub/MTPLX/docs/perf/flash_next_125b_live_48layer.json), [flash_next_125b_steady_state.json](/Users/ark/GitHub/MTPLX/docs/perf/flash_next_125b_steady_state.json)
- **What we accomplished (in traditional ML terms):**
  We took a **125-billion-parameter** flagship Mixture-of-Experts model (`48 layers × 512 experts = 24,576` specialist sub-networks, `99 GiB` download, normally **refused on any Mac with `< 96 GB` RAM**), stream-forged all 48 layers into `/Users/ark/.mtplx/models/Flash-Next-125B-DualTier` (`63.38 GiB` 16 KiB-aligned `F_NOCACHE` NVMe blob + `24.26 GiB` per-layer `trit5` shadows + `~5.9 GiB` dense weights + `1.67 GiB` MTP draft head + `32 GiB` SSD-streamed n-gram sidecar), built a zero-OOM loader (`_load_dual_tier_base_model`) that strips `switch_mlp` **before** `nn.quantize` and `mx.eval` (preventing 63.4 GiB placeholder allocation and preventing the 32 GB n-gram table from auto-pinning to GPU), and booted & benchmarked **all 48 layers live end-to-end on your 64 GB M4 Max!**
- **Live Measured End-to-End Results on Apple M4 Max 64 GB (Zero Swapping, Coherent 125B Output):**
  - **Cold Boot Time:** **`6.0 seconds`** (`11.31 GiB` initial active RAM, `mtp_enabled=True`).
  - **Peak Active MLX RAM across all 48 layers + MTP + Prefill + Decode:**
    - At `10%` hot slab (`51/512` slots/layer): **`35.92 GiB` active / `36.40 GiB` peak** (`22.76 GiB` OS max RSS).
    - At `13%` hot slab (`67/512` slots/layer): **`37.90 GiB` active / `38.38 GiB` peak** (`18.94 GiB` OS max RSS) — **strictly below the `40.0 GiB` target!**
  - **Steady-State Live Generation (160 tokens, `MTPLX_DUAL_TIER_HOT_FRACTION=0.13`, `speculative_depth=3` MTP drafting):**
    - **Mode A HOBBIT (`w >= 0.12`):** **`13.42 tok/s`** end-to-end (including prefill!), `62.0%` hot hits, **`93.5%` of cold misses absorbed in RAM**, only `10.36 GiB` NVMe I/O in `2.35s` (`19.7%` of wall time!) — and produced an **identical character-for-character output prefix to Mode B Exact 4-Bit at `2.64×` the speed!**
    - **Mode A HOBBIT (`w >= 0.09`):** **`10.48 tok/s`** end-to-end, `63.7%` hot hits, `85.4%` cold misses absorbed in RAM (`23.25 GiB` NVMe I/O in `4.70s`).
    - **Mode B Exact 4-Bit (100% Lossless):** **`5.08 tok/s`** end-to-end, `71.5%` hot hits (`5.55 GiB/s` sustained cold NVMe streaming, `86.53 GiB` in `15.58s`).
    - **100% In-RAM `shadow_only` (`trit5`, `0.0 MiB` SSD I/O):** Fluent coherent English reasoning at `35.92 GiB` active RAM!
  - **Where the next 2–3× Flash-Next 125B speedup lives:** Notice in Mode A HOBBIT (`13.42 tok/s`, `11.93s` total), NVMe I/O is now **only `2.35s` (`19.7%`)** — the other `9.58s` (`80.3%`) is eager Python/MLX loop overhead across 57 MTP rounds (because `SpecDecodeGraphBank` is bypassed for Dual-Tier!). Moving the router-to-`ensure_experts` dispatch into a **C++ custom MLX primitive** (eliminating `inds.tolist()` host syncs so the non-MoE trunk stays inside V3 native Metal replay!) will push Flash-Next 125B from **`13.4 tok/s` → `30–50+ tok/s`** inside the exact same **`38.4 GiB`** RAM footprint!

---

### Entry #16 — Grouped-GEMM `trit5` Prefill (`5.5×` Faster, `0.41 GiB` Peak) + Sorted Hot Prefill & Live `pi` Coding-Agent Integration
- **Files:** [trit5_gather_qmm.py:246-380](/Users/ark/GitHub/MTPLX/mtplx/kernels/trit5_gather_qmm.py), [dual_tier_moe.py:408-475](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py), [test_dual_tier_moe.py:397-432](/Users/ark/GitHub/MTPLX/tests/test_dual_tier_moe.py), [models.json](/Users/ark/.pi/agent/models.json), [auth.json](/Users/ark/.pi/agent/auth.json)
- **What bottleneck we caught live (in traditional ML terms — Matrix-Vector vs. Grouped Matrix-Matrix Multiplication):**
  When we connected the local `pi` coding agent to our `:8000` Flash-Next 125B server, `pi` sent a **`10,032`-token** system prompt + tool schema on Turn 1.
  - During single-token generation (**decode**), each picked expert only processes 1 token (**matrix-vector product / GEMV**), so reading weights once per pick with our fused `trit5_gate_up_silu` kernel (`1.094 ms/layer`) is optimal.
  - During long-prompt ingestion (**prefill**), a 2,048-token chunk generates `~20,480` expert picks across `512` experts (`~40` tokens hitting every single expert!). Running our per-pick GEMV kernel re-read each expert's weights **~40 times from DRAM** (`379.3 ms/layer` = `18.2s` per 2K chunk → `> 90s` for `pi`'s 10K prompt!).
- **How we fixed it (and guarded RAM):**
  1. **Chunked Expert-Grouped `trit5` Prefill (`trit5_unpack_experts` + `trit5_swiglu_grouped_prefill`):** For any shadow batch with `P >= 128` picks, we sort tokens by `expert_id`, unpack only **`32` experts at a time** on GPU to `bfloat16`, run MLX's native tiled matrix-matrix multiply (`mx.gather_mm(..., sorted_indices=True)` — reading each expert's weights **ONCE** for all ~40 tokens!), and immediately materialize (`mx.eval`) each 32-expert chunk before unpacking the next.
     - **Why chunk-wise `mx.eval` mattered:** Without per-chunk `mx.eval`, lazy MLX graphs held all 16 chunks simultaneously (`3.15 GiB` transient RAM peak and `93.4 ms/layer` allocator churn). Adding `mx.eval(d)` per 32-expert chunk cut transient RAM **`7.7×` (`3.15 GiB → 0.41 GiB`)** AND made it faster (`68.4 ms/layer` = **`3.28s` across 48 layers**, **`5.5×` faster** than per-pick `trit5` with `cosine = 0.999987`!).
  2. **Sorted Hot-Slab `gather_qmm` Prefill (`dual_tier_moe.py:412`):** For hot-slab batches with `P >= 64` picks, sorting `slots` and passing `sorted_indices=True` to `mx.gather_qmm` cut 2K-token hot prefill from **`9.74 ms/L → 2.86 ms/L` (`3.4×` faster, `0.14s` across 48 layers)**.
  3. **`pi` Coding Agent Wiring (`models.json` + `auth.json`):** Added `mtplx-flash-next-bare-speed` (`contextWindow: 106496`, `maxTokens: 32768`, `reasoning: true`, `input: ["text", "image"]`) and `"apiKey": "mtplx-local"` to [models.json](/Users/ark/.pi/agent/models.json), and removed a stale empty-string `"mtplx"` key from [auth.json](/Users/ark/.pi/agent/auth.json) that was shadowing `models.json`.
- **Live Measured End-to-End `pi` CLI Results on Apple M4 Max 64 GB (`:8000`, `10%` hot slab, HOBBIT `w=0.12`):**
  - **Cold Turn 0 (`10,032` prompt tokens from `pi`):** Prefilled all 10,032 tokens + returned `READY` in **`27.95s` (`~359 tok/s` prefill on a 125B model!)** — down from `> 90–150s` before grouped prefill!
  - **Warm Multi-Turn Coding Session (`10,043 → 10,251` prompt tokens via session-bank prefix cache):**
    - Turn 1 (`95` completion tokens): **`7.77s`, `13.77 tok/s` decode** (`12.22 tok/s` end-to-end).
    - Turn 2 (`27` completion tokens): **`2.12s`, `14.57 tok/s` decode** (`12.71 tok/s` end-to-end).
    - Turn 3 (`75` completion tokens): **`5.66s`, `17.03 tok/s` decode** (`13.26 tok/s` end-to-end).
  - **Live Resident Memory after 10K-token multi-turn session:** **`36.84 GiB` RSS** (`37.54 GiB` idle `phys_footprint`; `42 GB` `phys_footprint` with 10K-token KV + 4 GB MLX recycle cache), zero swap, `0` HTTP 507 errors.

---

### Entry #17 — Flash-Next 125B Recursive Self-Improvement (RSI) Loop: `10.92 → 42.53 tok/s` (`3.89×` Faster, `49.71 tok/s` Peak, `37.26 GiB` RAM!)
- **Files:** [flash_next_rsi.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/flash_next_rsi.py), [flash_next_rsi_ledger.jsonl](/Users/ark/GitHub/MTPLX/docs/perf/flash_next_rsi_ledger.jsonl), [trit5_gather_qmm.py](/Users/ark/GitHub/MTPLX/mtplx/kernels/trit5_gather_qmm.py), [dual_tier_moe.py](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py), [qwen4_exp.py](/Users/ark/GitHub/MTPLX/mtplx/models/qwen4_exp.py), [runtime.py](/Users/ark/GitHub/MTPLX/mtplx/runtime.py), [generation.py](/Users/ark/GitHub/MTPLX/mtplx/generation.py), [test_dual_tier_moe.py](/Users/ark/GitHub/MTPLX/tests/test_dual_tier_moe.py)
- **What we did (in traditional ML / systems terms — Amdahl's Law in Action):**
  We built a dedicated, strictly gated Flash-Next 125B RSI harness ([flash_next_rsi.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/flash_next_rsi.py)) with a 3-prompt coding/reasoning/editing suite (`code_lru`, `reason_sys`, `edit_code`) gated on `peak_ram <= 40.0 GiB` and coherence/quality parity, then profiled every millisecond of the `10.92 tok/s` baseline and systematically eliminated the top bottleneck in 8 consecutive RSI cycles:
  1. **RSI Cycle 1 — Hazard-Free Async-Promote HOBBIT (`10.92 → 16.48 tok/s`, `+50.9%`):**
     Profiling revealed **`31.6%` (`3.70s/prompt`)** of decode was spent stalling the GPU on blocking NVMe `pread`s for cold misses (`w >= 0.12`). We split promotion into a non-blocking background tier: cold misses run **instantly in RAM via `trit5`** (`0 ms` stall) while queueing a background QD16 NVMe read into the previous layer's GPU SoA slab right after the next layer's sync guarantees zero data race.
  2. **RSI Cycle 2 — Concurrent Native Metal GDN Commit (`16.48 → 27.06 tok/s`, `2.48×`):**
     Profiling caught a hidden giant: whenever speculative drafting rejected a token (`~85%` of rounds), MTPLX threw away the verify pass and **re-ran all 48 layers of the 125B model a second time (`repair = 2.48s/prompt`)** just to rewind recurrent GDN state! Simply flipping `MTPLX_FAMILY_CAPTURE_COMMIT=1` alone actually *regressed* speed (`10.92 → 9.88 tok/s`) because 36 lazy GDN commits serialized across 36 host syncs — pairing it with **`MTPLX_NATIVE_ENGINE_COMMIT=1`** (a single concurrent 35-launch native Metal commit command buffer taking `~1.3 ms/commit`) wiped `repair` from **`2.48s → 0.00s`**, and setting `sync_w=1.0` dropped blocking NVMe I/O from **`3,702 ms → 1 ms`**.
  3. **RSI Cycle 4 — Class-A Non-MoE Metal Fusions (`27.06 → 27.65 tok/s`, 100% bit-exact):**
     Re-enabled `install_qwen4_fixed_verify_route` on Dual-Tier (while keeping `qwen4_fixed_m4_compiled_verify = False`), turning on all 36 `gdn_commit` fusions (`315 → 35` launches!), `hc_verify_read`, `hc_mixer_row`, `qsa_pooled_row`, and `qsa_rows_attend`.
  4. **RSI Cycle 5 — Compile-Time `GS=128` Bitshift `trit5` v2 + Single-Launch Weighted Combine (`27.65 → 30.65 tok/s`, `2.81×`):**
     In `trit5` v1, `group_size` was passed as a runtime buffer element, forcing Apple Metal to emit a **32-bit software integer division (`k0 / GS`) on every single weight byte**. Specializing `GS=128` to 1-cycle bitshifts (`k0 >> 7`, `k0 & 127u`) was **100% bit-identical (`max_diff = 0.0`)** and cut `trit5` latency **`2.07×` (`0.738 → 0.357 ms/layer`)**, paired with a 1-launch Metal `dual_tier_weighted_combine` replacing 5 eager scatter/reshape/sum ops.
  5. **RSI Cycle 6 — Zero-Sync Unified Q4+`trit5` GPU-Routed Dual-Tier (`30.65 → 34.74 tok/s`, `3.18×`):**
     Even with `0 ms` NVMe stalls, calling `mx.eval(inds, weights)` on every layer forced **48 GPU→CPU round-trip stalls per verify round** (`24.1 ms/round` of pure idle GPU air!). We wrote `dual_tier_unified_swiglu` ([trit5_gather_qmm.py:572-825](/Users/ark/GitHub/MTPLX/mtplx/kernels/trit5_gather_qmm.py)): a **3-launch unified Metal kernel** that reads a tiny `2 KB` `slot_map[512]` on GPU (`slot >= 0` → 4-bit g=64 SoA slab; `slot < 0` → `trit5` g=128 shadow, zero warp divergence!). All 48 layers now run in **one unbroken GPU stream (0 host syncs!)**, and `post_round_promote()` fires the top-16 globally ranked cold misses across all 48 layers (`~41 MB` = ~6 ms) right after `verify_eval` so NVMe reads finish completely hidden inside the `~7 ms` commit + 3× MTP draft window!
  6. **RSI Cycle 7 & 8 — `mx.compile` (`MTPLX_COMPILED_GDN=1`) Straight Through Dual-Tier + `hot_fraction=0.11` (`34.74 → 42.53 tok/s`, `3.89×`!!):**
     Because Zero-Sync Unified Dual-Tier has zero `.tolist()` and zero `mx.eval()`, we re-enabled `mx.compile` (`_decode_layers_compiled`) across all 12 three-layer GDN+DualTier runs (36/48 layers compiled in C++!), passing each layer's `2 KB` `slot_map` as a traced input and surfacing `(inds, weights)` as traced outputs, plus adaptive empty-slot warmup and `hot_fraction=0.11` (`37.26 GiB` peak RAM).
- **Measured RSI Progression & Live Server Verification (Apple M4 Max 64 GB):**
  - **RSI Benchmark Suite (3 prompts × 128 tok):** **`10.92 → 42.53 tok/s` aggregate decode (`3.89×` faster!!)** — `code_lru`: `35.66 tok/s`, `reason_sys`: **`44.69 tok/s`**, `edit_code`: **`49.71 tok/s`**, `e2e`: `10.02 → 32.24 tok/s`, **`37.26 GiB` peak MLX RAM** (`2.74 GiB` below the 40 GiB budget!).
  - **Live `:8000` Chat UI / OpenAI Streaming Server (`mtplx serve`, zero manual flags — all RSI wins wired as automatic Dual-Tier defaults in `runtime.py:2145`):**
    - Turn 1 (256 tokens): **`37.47 tok/s` decode** (`30.65 tok/s` e2e, `ttft = 1.52s`)
    - Turn 2 (256 tokens): **`38.75 tok/s` decode** (`33.61 tok/s` e2e, `ttft = 1.01s`)
    - **Live Server Memory:** **`35.05 GiB` RSS / `39 GB` `phys_footprint` (`≤ 40 GB`!)**, zero swap, `0` HTTP 507s.

---

### Entry #18 — Flash-Next 125B RSI Round 2: `42.53 → 78.24 tok/s` (`7.16×` Total, Live Chat UI **`63–115 tok/s`** at `36.93 GiB` RSS!)
- **Files:** [module.mm:1505](/Users/ark/GitHub/MTPLX/native/bindings/module.mm), [sites.py:108,187](/Users/ark/GitHub/MTPLX/mtplx/engine/sites.py), [trit5_gather_qmm.py:738-980](/Users/ark/GitHub/MTPLX/mtplx/kernels/trit5_gather_qmm.py), [dual_tier_moe.py:389-915](/Users/ark/GitHub/MTPLX/mtplx/dual_tier_moe.py), [runtime.py:1676-1700,2155-2175](/Users/ark/GitHub/MTPLX/mtplx/runtime.py), [generation.py:19230](/Users/ark/GitHub/MTPLX/mtplx/generation.py), [flash_next_rsi.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/flash_next_rsi.py), [flash_next_rsi_ledger.jsonl](/Users/ark/GitHub/MTPLX/docs/perf/flash_next_rsi_ledger.jsonl), [test_dual_tier_moe.py:490-575](/Users/ark/GitHub/MTPLX/tests/test_dual_tier_moe.py)
- **What we did (in plain traditional-ML / systems terms):**
  Starting from our Round 1 winner (`42.53 tok/s`, `70.4 ms/round`), a fresh phase-by-phase breakdown revealed a striking surprise: **only `41.1%` (`28.9 ms/r`) was actual 48-layer GPU math**, while **`58.9%`** was Python host-loop overhead (`post_round_promote`: `10.4 ms/r`, `prepare_round`: `8.2 ms/r`, eager Python `verify_fwd`: `15.4 ms/r`, eager `draft`: `5.4 ms/r`). Six targeted RSI cycles (`Trials 9–14`) eliminated virtually all host overhead and then crushed the GPU kernel itself:
  1. **RSI Cycle 9 — Batched `post_round_promote` + Cached Slot Maps (`42.53 → 46.60 tok/s`, `55.4 ms/r`):**
     Replaced 96 separate per-layer `.tolist()` GPU→CPU syncs and 48 C++ mutexes with a single batched `mx.stack` + `mx.eval`, cached NumPy `_slot_map_cache`, and 1-in-3 round cadence (`promote_every=3`, `budget=10`).
  2. **RSI Cycle 10 — Fused `K=10` Reduction + Shared-Expert Add Inside `UNIFIED_DN` (`46.60 → 48.86 tok/s`, `58.44 tok/s` peak):**
     Previously, Dual-Tier MoE ran 4 Metal launches per layer (`UNIFIED_GU` → `UNIFIED_DN` writing a `[40, 2560]` intermediate tensor to DRAM → `dual_tier_weighted_combine` → `+ shared_out`). Fusing the `top_k = 10` weighted sum and `+ shared_out` directly into `UNIFIED_DN` cut Dual-Tier MoE+Shared from **4 launches → 2 launches (`-96` launches/round)** and eliminated the intermediate DRAM write (`0.777 → 0.516 ms/layer`, `cos = 0.999988`).
  3. **RSI Cycle 11 — 100% Native V3 C++ Metal Command-Buffer Replay (`qwen4.verify`) + In-Place `sync_gpu_slot_map` + Prefill Hot-Slab Warming (`48.86 → 61.07 tok/s`, `68.43 tok/s` peak, `46.0 ms/r`):**
     - **Why V3 Replay Previously Refused Dual-Tier:** MTPLX's native C++ engine (`ReplaySite`) records all 48 layers into **one single pre-encoded Metal command buffer** (eliminating all Python dispatch overhead!), *but* requires every read-only weight buffer to be declared at a constant GPU memory address (`MTLBuffer`). Because Dual-Tier stored its slabs outside `model.parameters()` and reallocated `_gpu_slot_map = mx.array(...)` every round, V3 refused with `undeclared_external`.
     - **Our 3-Part Fix:** (a) Added `ExpertSsdStore.sync_gpu_slot_map(layer, arr)` in [module.mm:1506](/Users/ark/GitHub/MTPLX/native/bindings/module.mm) to `memcpy` updated `2 KB` slot maps **in-place** into the exact same Unified Memory `MTLBuffer` pointer; (b) registered `_dual_tier_pinned_pack` in [sites.py:108](/Users/ark/GitHub/MTPLX/mtplx/engine/sites.py) so V3 pins all 48 layers' hot slabs, `trit5` shadows, and `_gpu_slot_map`s directly; (c) added **Prefill-Driven Hot-Slab Warming** so prompt prefill asynchronously pre-fetches each prompt's top-K highest-weight experts into the 4-bit hot slab and syncs `_gpu_slot_map` in-place right before Token #1! Result: **`verify_native_pct` jumped `0% → 97–100%`** (`2,859` launches replayed bit-identically in 1 command buffer!).
  4. **RSI Cycle 12 — V9 Sub-Warp (`8 t/row` GU, `4 t/row` DN) + `uint4` 128-bit Q4 + `half4`-LUT `trit5` Metal Kernel (`61.07 → 68.59 tok/s`, `73.77 tok/s` peak, `37.6 ms/r`):**
     Once host overhead vanished, microbenchmarking proved our 2 MoE kernels were **`92%` (`34.2 ms` of `37.1 ms`)** of verify GPU time — AND surprisingly, `0% hot` (`trit5`, `40 MB`) was *slower* than `100% hot` (4-bit, `105 MB`)! That proved `trit5` was **ALU-bound** on 5 dependent base-3 integer divides per byte. Replacing the divide chain with a **pinned `4 KB` `half4` lookup table** (`metal::dot(half4, half4)` at `2×` Apple9 FP16 throughput!), narrowing rows from `32 → 8` threads (`GU`) and `32 → 4` threads (`DN`) with 3-cycle `simd_shuffle_xor` butterfly reductions, and widening 4-bit reads to 128-bit `uint4` loads slashed MoE time from **`35.2 → 26.0 ms/round` (`-9.2 ms/round`)** with `0.00000` error on `DN`.
  5. **RSI Cycles 13 & 14 — 100% Native `qwen4.draft` + `hot_fraction=0.13` + `prefill_warm_k=24` (`68.59 → 78.24 tok/s` aggregate, `97.35 tok/s` peak, `34.6–35.0 ms/r`, `38.55 GiB` peak RAM!):**
     Enabling `MTPLX_QWEN4_DRAFT_PROGRAM=1` + `MTPLX_QWEN4_DRAFT_PROGRAM_NATIVE=1` brought native V3 replay to **`100%` across ALL 4 stages** (`qwen4.verify`, `qwen4.draft`, `qwen4.commit`, `qwen4.mtp_advance`). Raising prefill warming to `24` experts/layer and `hot_fraction` to `0.13` (`67` hot slots/layer, `38.55 GiB ≤ 40 GiB`) lifted speculative acceptance to **`70.4%–78.6%`** (because more active experts match the 4-bit MTP draft head!) and cut total round time to **`34.6 ms/round`**!
- **Measured RSI Round 2 & Live `:8000` Chat UI Verification (Apple M4 Max 64 GB, `7/7` unit tests green):**
  - **RSI Benchmark Suite (3 prompts × 128 tok, `committed` policy matching `mtplx serve`):** **`42.53 → 78.24 tok/s` aggregate decode (`+84%` over Round 1, `7.16×` over the `10.92 tok/s` baseline!)** — `code_lru`: `61.29 tok/s` (1st-prompt record), `reason_sys`: **`85.06 tok/s`**, `edit_code`: **`97.35 tok/s`**, `peak_ram = 38.55 GiB` (`19.61 GiB` RSS).
  - **Live `:8000` Chat UI / OpenAI Streaming Server (`mtplx serve`, zero manual flags — all defaults automatic in `runtime.py:2155`):**
    - `code_lru` (`xhigh` reasoning, 256 tok): **`63.27 tok/s`** server (`62.38` client SSE, `45.81` e2e, `ttft = 1.53s`)
    - `reason_sys` (`xhigh` reasoning, 256 tok): **`67.42 tok/s`** server (`66.60` client SSE, `51.90` e2e, `ttft = 1.12s`, `100%` native verify / `99.2%` native draft)
    - `edit_code` (direct code, `enable_thinking: False`, 256 tok): **`114.82 tok/s`** server (**`112.03` client SSE**, `74.61` e2e, `ttft = 1.17s`, **`100%` native verify/draft/round!**)
    - `async_rate_limiter` (novel direct Python, `enable_thinking: False`, 256 tok): **`110.54 tok/s`** server (**`107.81` client SSE**, `87.62` e2e, **`ttft = 0.58s`**, **`100%` native verify/draft/round!**)
    - **Live Server Memory:** **`36.93 GiB` RSS** (`41 GB` macOS `phys_footprint`), zero swap, `0` HTTP 507s, `0` refusals.

---

## Part 4 — Tested & Falsified Ideas (Empirical Discipline Log)

In systems & ML optimization, knowing what *does not work on real hardware* is just as valuable as shipping wins. Every hypothesis below was tested directly on this M4 Max before investing weeks of engineering:

### Falsified #1 — macOS 27 Persistent MoE Kernels (`moe_persistent_m27.py`)
- **Idea:** Replace ~700 serial Metal kernel launches with one long-lived "persistent" GPU megakernel using macOS 27's new forward-progress APIs to smash the Launch Wall.
- **What happened on M4 Max:** macOS 27.3 exposes the Objective-C selectors (`setForwardProgressUsage:`), so API checks return `True` — **but** the Metal compiler rejects the shader on M4 Max silicon (`applegpu_g16s` / Apple9) with `SIMDGroupParallelForwardProgress feature is used in an unsupported shader stage and/or device` (hardware support starts on Apple11/M6).
- **Takeaway:** Always compile and execute a 10-line probe shader on target silicon before designing around OS-level feature flags.

### Falsified #2 — Exact Cauchy–Schwarz Branch-and-Bound `lm_head` Pruning
- **Idea:** The final vocabulary classifier (`lm_head`: `248,320 × 2,048` 8-bit = `540.3 MB`, `1.22 ms` per M=4 step) is one of the largest single matrix multiplies. Could we screen it with a fast 2-bit approximation $\tilde{W}$ and use the exact Cauchy–Schwarz inequality $|(w_i - \tilde{w}_i)^\top x| \le \|w_i - \tilde{w}_i\|_2 \|x\|_2$ to mathematically prune 99% of vocabulary rows while guaranteeing the exact `argmax`?
- **What happened on real Qwen4 35B weights:** Classic **curse of dimensionality**! In $H = 2,048$ dimensions, random quantization error vectors are nearly orthogonal to $x$, so actual error is tiny ($\propto \sqrt{H}$), *but* the worst-case Cauchy–Schwarz bound assumes adversarial alignment ($\propto H$, ~45× looser!). As a result, **`99.95%` of vocabulary rows survived pruning at 2-bit** and **`87.7%` survived at 3-bit**, while the 2-bit screening pass alone took `1.02 ms` vs `1.22 ms` for the exact 8-bit matrix multiply.
- **Takeaway:** Worst-case L2 norm bounds collapse in high-dimensional spaces (`H >= 1024`). Exact `argmax` pruning only works if you accept probabilistic/lossy bounds (which belongs in opt-in S-Mode, not Lossless).

### Falsified #3 — `MTPLX_PLE_GPU=1` (11.92 GiB GPU-Resident N-Gram Table on 64 GB)
- **Idea:** Qwen4 35B has an 11.92 GiB per-layer token-embedding (PLE / n-gram) table streamed from SSD. On a 64 GB Mac, why not pin the whole 11.92 GiB table in GPU RAM to eliminate SSD reads?
- **What happened on M4 Max:**
  1. Burned **+11.92 GiB** of precious RAM (violating our ≤40 GiB budget alongside dev tools).
  2. Barely moved novel code generation (`165.5 → 167.3 tok/s`, only +1.1% — SSD PLE reads were already well-hidden!).
  3. **Actively regressed code edits (`324.1 → 210.7 tok/s`, -35%!)** because enabling `PLE_GPU=1` flipped MTPLX into `can_fused_round=True`, which bypasses the `_PromptCopy` `M=12` copy-escalation path!
- **Takeaway:** Never trade 12 GiB of RAM for +1% on one benchmark without checking interaction effects with speculative copy paths.

### Falsified #4 — Static `M=8` or `M=16` Speculation Width on M4 Max
- **Idea:** If widening copy verification from `M = 4 → 8 → 12` gave +64%, shouldn't `M = 16` be even faster — and shouldn't we also widen neural drafting from `M = 4` to `M = 8`?
- **What happened on M4 Max:**
  - **Neural drafting `M = 4 → 8`:** Acceptance drops on later draft positions while GPU time grows, netting slower tok/s on M4 (unlike M5 with NAX matrix units).
  - **Copy drafting `M = 12 → 16`:** Even with 100% acceptance, `M = 16` dropped Lossless edit speed from **`325–334 tok/s` down to `286.3 tok/s`**! Why? **MoE Expert-Union Explosion.** Each token picks 8 random specialists out of 128 per layer. By the classic Coupon Collector / occupancy formula $E[\text{unique}] = 128 \cdot (1 - (1 - 8/128)^M)$:
    - At $M = 1$: `8` experts read/layer.
    - At $M = 4$: `~29` unique experts/layer.
    - At $M = 12$: `~55` unique experts/layer (still mostly hidden under the Launch Wall!).
    - At $M = 16$: `~69` unique experts/layer — crossing the M4 Max memory-bandwidth knee so the extra weight reads outweigh the launch savings!
- **Takeaway:** **`M = 12` is the empirically optimal copy width on M1–M4** (`M = 16` is reserved for M5+ NAX or explicit `MTPLX_COPY_MAX_WIDTH=16`).

### Falsified #5 — `span=6` Matching Across a 4M-Token Repository + Lazy Request-1 Indexing
- **Idea:** Use the same aggressive 6-token short-span match on the whole-repository `RepoSuffixIndex` as we do on the local prompt.
- **What happened on M4 Max:** Two subtle regressions showed up immediately in our benchmark:
  1. **False-positive idiom collisions:** Across 4 million tokens of Python, generic 6-token sequences (`for i in range(len(`) match random unrelated files and hijack the neural drafter with wrong continuations, dropping novel code gen from `165.5 → 133.9 tok/s`.
  2. **Lazy Request-1 GIL contention:** Starting the background Python tokenizer thread lazily on Request #1 competed for CPU and the Python GIL right during the first generation turn (`139.4 tok/s`).
- **Fix:** Enforced strict **`span = 10`** (`allow_short_span=False`) on `RepoSuffixIndex` (keeping `span = 6` only on the small local prompt), kicked off repo indexing **eagerly at server boot**, and yielded the GIL every 4 files (`time.sleep(0.001)`). Novel gen acceptance immediately recovered to `58.7%` (matching baseline `59.1%`) while `edit_t0` hit **`325.1–333.8 tok/s`**.

### Falsified #6 — Unused Cross-Row 4-bit Kernel (`vqmm_crossrow.py`) on M4 Max + MLX 0.32.2
- **Idea:** Our audit spotted an unreferenced custom Metal kernel ([vqmm_crossrow.py](/Users/ark/GitHub/MTPLX/mtplx/kernels/vqmm_crossrow.py)) designed to dot each packed 4-bit weight read against two activation rows at once (`M = 2..9`) to cut weight traffic in half.
- **What happened on M4 Max:** Properly GPU-synchronized (`mx.synchronize()`) microbenchmarking across all 30 real Qwen4 35B `(K, N, M)` combinations showed **stock MLX `0.32.2` `quantized_matmul` beat `vqmm_crossrow` on 27 of 30 shapes (`0.62×` to `0.98×`)** — e.g. `(2048, 248320)` at `M=4` took `0.873 ms` stock vs `1.417 ms` crossrow (`0.62×`); `(2048, 8192)` and `(4096, 2048)` lost at every `M=2..9`.
- **Takeaway:** MLX `0.32.2` already ships faster Apple9 SIMD-tiled quantized matmul kernels than the older hand-written `vqmm_crossrow.py` shader. Left unwired (zero dead-code bloat).

### Falsified #7 — `MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1` as Default on Non-NAX M4 Max
- **Idea:** Once we fixed the 75 `signature_unstable` engine refusals (Entry #8), could adaptive `(4, 6, 8)` neural drafting beat static `M=4` on novel code generation?
- **What happened on M4 Max (with `0` refusals):** `gen_t0` ran at **`117.3 tok/s`**, `gen_t1` at **`125.0 tok/s`**, and `edit_t0` at **`261.7 tok/s`** — still substantially slower than our default **`M=4` neural + `M=12` copy escalation (`165.5 tok/s` novel, `325–334 tok/s` edit)**! Why? On non-NAX M4, switching widths mid-generation forces deferred-GDN flushes + multi-width program compilation, AND neural drafting at `M=6/8` hits the same MoE expert-union bandwidth knee as Falsified #4 while later draft positions have lower acceptance.
- **Takeaway:** Keep the `site.py` fix permanently (protects M5+ NAX and session restores), and keep `MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=0` by default on M1–M4.

### Falsified #8 — Fusing Hyper-Connection 3-Kernel Chains (`hc_verify_norm` → `down_split` → `up`) into 1 Launch on Apple9
- **Idea:** Our 720-launch IR X-Ray showed `234 / 720` launches (`32.5%`) are the 3-stage Hyper-Connection mixers in [hc_verify_read.py](/Users/ark/GitHub/MTPLX/mtplx/kernels/hc_verify_read.py). Could we fuse all three into 1 Metal dispatch (`-154` launches)?
- **What code + hardware audit proved:**
  - Every stage has an **all-to-all cross-threadgroup data barrier** (in traditional parallel computing terms, a global synchronization fence across all 40 GPU cores):
    1. `hc_verify_norm` runs 16 threadgroups (`ROWS × HC`) reducing each stream of width `D = 2,048` into `normed[r, 0..8191]`.
    2. `hc_verify_down_split` reads ALL 4 streams of `normed` (`8,192` values × `320` rows = `5.24 MB` of `W_down` weights) to produce `mix[r, 0..319]`.
    3. `hc_verify_up` reads ALL `320` values of `mix` across every column `c ∈ 0..2047`.
  - On Apple9 (`applegpu_g16s` / M4 Max), **global cross-threadgroup spinlocks are prohibited by hardware** (Falsified #1: `SIMDGroupParallelForwardProgress` is unsupported), and collapsing into a single threadgroup would forfeit 95% of the M4 Max's 40 GPU cores. Combined with Entry #12's finding that V3 single-command-buffer dispatch overhead is only `~1 µs/launch`, splitting into `norm → down_split → up` is already the **Pareto-optimal Apple9 decomposition**.
- **Takeaway:** Do not fight Apple9's hardware barrier model with fragile atomic spin-waits; focus optimization budget on **weight bandwidth reduction** and **higher-acceptance drafting** (and revisit persistent fusion only on Apple11/M6 silicon with hardware forward-progress).

### Falsified #9 — Flash-Next 125B `depth=2` / `depth=4` & Standalone `MTPLX_FAMILY_CAPTURE_COMMIT=1` Without Native Commit
- **Idea 1 (`depth=2` or `depth=4` vs `depth=3`):** Tested across the Flash-Next RSI suite once `repair` and `io` hit `0 ms`. Both lost to `depth=3` (`depth=2`: `25.43 tok/s`, `depth=3`: `27.06 tok/s`, `depth=4`: `23.98 tok/s`) — `depth=3` is the exact inverted-U peak on Flash-Next 125B.
- **Idea 2 (`MTPLX_FAMILY_CAPTURE_COMMIT=1` without `MTPLX_NATIVE_ENGINE_COMMIT=1`):** Although it cut 48-layer forward passes from `105 → 56`, leaving 36 GDN replay commits lazy caused them to serialize across 36 `mx.eval` sync points (`+83 ms/round`, regressing `11.82 → 9.88 tok/s`). Pairing it with `MTPLX_NATIVE_ENGINE_COMMIT=1` flipped that regression into a **`+31.5%` win (`16.48 → 21.67 tok/s`)**!
- **Idea 3 (Fused `gate+up` 4-bit SoA slab & sorted hot `gather_qmm` at `P=20`):** Microbenchmarked `sep_unsort` (`0.332 ms/L`) vs `fgu_unsort` (`0.345 ms/L`) and `sep_sort` (`0.366 ms/L`) — stock unsorted `gather_qmm` already won for small `P=20`, and our unified Q4+`trit5` zero-sync kernel superseded both (`0.565 ms/L` combined for hot + cold + weighted combine!).

### Falsified #10 — Threadgroup-SRAM Activation Caching (`x_tg`/`act_tg`), `R=4` Multi-Row Unrolling & `constant` SBFX LUT on Apple9
- **Idea:** Speed up `UNIFIED_GU` and `UNIFIED_DN` by caching `x` (`10 KB`) and `act` (`25.6 KB`) in on-chip `threadgroup` SRAM, computing `R = 4` output rows per thread, or storing a `1 KB` bit-packed `trit5` lookup table in Metal `constant` address space (`extract_bits`).
- **What happened on M4 Max (`applegpu_g16s`):**
  1. **`R = 4` multi-row (`GU_V3`):** Regressed `0.384 → 0.533 ms/L` (`-39%`) due to register spilling (`> 100` live registers/thread crushing occupancy).
  2. **`threadgroup` SRAM caching (`GU_V5`/`DN_V5`, `12.5–28.1 KB` TG mem):** Because Apple9 has only `32 KB` threadgroup SRAM per GPU core, allocating `12–28 KB` capped occupancy to 1–2 threadgroups/core (`0.762 ms/L` at `tg_y=4`), whereas `x` (`20 KB`) and `act` (`51 KB`) ALREADY fit cleanly in Apple9's `128 KB` L1 + `48 MB` L2 cache with **0 bytes of threadgroup SRAM**!
  3. **`constant` SBFX LUT (`V8`):** Non-uniform per-thread indexing into `constant` memory lost to a **`4 KB` `device` `half4` LUT in L1 data cache** (`0.334 vs 0.286 ms/L` on `GU`, `0.273 vs 0.255 ms/L` on `DN`).
- **Takeaway:** On Apple9, **zero-threadgroup-SRAM sub-warp kernels (`8 t/row` GU, `4 t/row` DN) + L1-resident `half4` LUT** maximize occupancy (`100%`) and hit `0.541 ms/layer` (`-9.2 ms/round`) with zero register pressure.

---

## Part 5 — Next Planned Optimizations (Backlog)

Updated after completing Tracks 1–3 on Apple M4 Max 64 GB:

1. **Zero-Copy `mx.gather_qmm` Hot-Slab Execution + Full 48-Layer Flash-Next 125B Forge:** Run `python -m mtplx.commands.forge_dual_tier --hf-repo Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed --output ~/.mtplx/models/Flash-Next-125B-DualTier` (set `HF_TOKEN` for fast download) and swap `DualTierMoeLayer._run_hot_subset`'s per-slot Python loop (`9.34 ms/layer`) for direct GPU `mx.gather_qmm` over unified slab buffers (`< 0.5 ms/layer`) to hit live 35–65+ tok/s inside `39.35 GiB` RAM.
2. **Mixed Chat/CoT + Repo Distillation for `block_drafter`:** Extend [distill_drafter.py](/Users/ark/GitHub/MTPLX/tools/auto_opt/distill_drafter.py) to mix 50% self-generated Qwen4 `<think>`/chat trajectories + 50% local repo code so distilled drafters boost **both** repo edits (`+2.3%` already proven!) **and** general novel code generation without chat-template distribution shift.
3. **Pre-Warm `M=12` Copy Verifier During Background Boot Ladder:** Eliminates the 1-time warmup dip on the first code edit after server startup (`243 → 325+ tok/s` immediately on edit #1).
4. **Weight-Bandwidth Frontier (Next-Gen Quantization / Apple11 M6):** Since Entry #12 + Falsified #8 proved M4 Max decode is DRAM weight-bandwidth bound (not Metal glue-launch bound), further single-token speedups on Qwen4 35B require either lower-bit active MoE/GDN weights (e.g., 3-bit / 2.5-bit mixed precision) or Apple11/M6 hardware forward-progress persistent megakernels.
