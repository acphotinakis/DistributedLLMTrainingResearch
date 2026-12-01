# Comprehensive LaTeX Revision Checklist (`paper.tex` & `ref.bib`)

This checklist consolidates all factual audit findings, mathematical corrections, structural additions, and prose/LaTeX cleanups needed before submitting your paper. Every item includes exact **Before** and **After** LaTeX blocks mapped to your current `paper.tex`.

---

## Priority 1: Mathematical & Algorithmic Corrections

### 1.1 Fix Incomplete AdamW Update Equation (Section 1.2)
* **Issue:** The current formula omits bias-corrected moment estimates ($\hat{m}_t, \hat{v}_t$) and the decoupled weight decay term ($-\eta \lambda W_t$) that distinguishes AdamW from standard Adam.
* **Action:** Update the equation and define $\lambda$.

**Before:**
```latex
(3)~\textbf{Optimizer Update Phase}: Parameters are updated using stochastic optimization algorithms (e.g., AdamW). In mixed-precision regimes, the optimizer tracks primary weights $W$, first-moment momentum estimates $m_t$, and second-moment variance estimates $v_t$ per step $t$: $W_{t+1} = W_t - \eta \cdot \frac{m_t}{\sqrt{v_t} + \epsilon}$, where $\eta$ is the learning rate and $\epsilon = 10^{-8}$.
```

**After:**
```latex
(3)~\textbf{Optimizer Update Phase}: Parameters are updated using stochastic optimization algorithms (e.g., AdamW). In mixed-precision regimes, the optimizer tracks FP32 primary weights $W$, first-moment momentum estimates $m_t$, and second-moment variance estimates $v_t$ per step $t$. Using bias-corrected estimates $\hat{m}_t = m_t / (1 - \beta_1^t)$ and $\hat{v}_t = v_t / (1 - \beta_2^t)$, AdamW applies decoupled weight decay $\lambda$: $W_{t+1} = (1 - \eta \lambda) W_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$, where $\eta$ is the learning rate and $\epsilon = 10^{-8}$.
```

---

### 1.2 Define $\Phi$ Explicitly & Scope Pipeline Activation Memory to GPipe vs. 1F1B (Section 1.4)
* **Issue 1:** $\Phi$ is used for parameter count here without definition, and later overloaded as communication bytes ($\Phi_{\text{DP}}, \Phi_{\text{ZeRO-3}}$) in Equation (6). Use $\Psi$ for model parameter count.
* **Issue 2:** Linear $O(V)$ activation memory growth only applies to flush-based all-forward-then-all-backward schedules (GPipe); 1F1B bounds peak in-flight microbatches to $O(PP)$.

**Before:**
```latex
(1)~\textbf{Per-Device Memory Footprint}: The capacity needed to host FP16/BF16 weights ($2\Phi$), gradients ($2\Phi$), FP32 master weights and AdamW states ($12\Phi$), and peak forward activation tensors;
```
*(and at the bottom of Section 1.4)*
```latex
Increasing microbatch count $V$ amortizes $F_{\text{bubble}} \to 0$, boosting utilization, but linearly expands active microbatches held concurrently in memory, inducing severe activation memory pressure. This fundamental tension demonstrates why individual parallelism strategies fail to scale past physical memory and network limits in isolation, necessitating the multi-dimensional taxonomy evaluated in Section~\ref{sec:parallelism_taxonomy}.
```

**After:**
```latex
(1)~\textbf{Per-Device Memory Footprint}: For a model with $\Psi$ parameters, the capacity needed to host FP16/BF16 weights ($2\Psi$), gradients ($2\Psi$), FP32 master weights and AdamW states ($12\Psi$), and peak forward activation tensors;
```
*(and at the bottom of Section 1.4)*
```latex
Increasing microbatch count $V$ drives $F_{\text{bubble}} \to 0$ and improves compute utilization, but under flush-based schedules (e.g., GPipe) it linearly increases the number of active microbatches held concurrently in memory ($O(V)$). Even under one-forward-one-backward (1F1B) scheduling—which caps in-flight microbatches at $O(PP)$—increasing pipeline depth $PP$ still induces severe activation memory pressure on early stages. This tension demonstrates why individual parallelism strategies fail to scale past physical memory and network limits in isolation, necessitating the multi-dimensional taxonomy evaluated in Section~\ref{sec:parallelism_taxonomy}.
```

---

### 1.3 Distinguish Update Equivalence from Convergence Guarantees (Section 2.7)
* **Issue:** Bulk Synchronous Parallelism (BSP) guarantees mathematical update equivalence to centralized mini-batch SGD, not convergence itself.
* **Action:** Replace the convergence claim and separate item (4) into a standalone lead-in paragraph so the 3-item list maintains parallel grammatical structure.

**Before:**
```latex
(1)~\textbf{Bulk Synchronous Parallelism (BSP)} enforces strict global synchronization barriers at every iteration step; while guaranteeing exact mathematical convergence, cluster throughput is bounded by tail-latency stragglers.
(2)~\textbf{Asynchronous Parallel Control (ASP)} eliminates barriers entirely, allowing workers to update shared parameters using stale local gradients ($\mathbf{g}_{t-\tau}$); this eliminates idle barrier stalls but risks gradient divergence.
(3)~\textbf{Stale Synchronous Parallelism (SSP)} enforces a bounded staleness threshold $\tau_{\max}$, allowing asynchronous execution only while the iteration gap between the fastest and slowest rank does not exceed $\tau_{\max}$.
(4)~\textbf{Straggler Impact \& Fault Recovery}: Synchronous models require global checkpoint restoration upon failure, incurring high storage I/O overhead to reload state tensors across thousands of nodes, whereas asynchronous paradigms offer greater fault resilience at the expense of convergence noise.
```

**After:**
```latex
(1)~\textbf{Bulk Synchronous Parallelism (BSP)} enforces strict global synchronization barriers at every iteration step; while preserving mathematical update equivalence to centralized mini-batch SGD, cluster throughput is bounded by tail-latency stragglers.
(2)~\textbf{Asynchronous Parallel Control (ASP)} eliminates barriers entirely, allowing workers to update shared parameters using stale local gradients ($\mathbf{g}_{t-\tau}$); this eliminates idle barrier stalls but introduces gradient noise that risks divergence.
(3)~\textbf{Stale Synchronous Parallelism (SSP)} enforces a bounded staleness threshold $\tau_{\max}$, allowing asynchronous execution only while the iteration gap between the fastest and slowest rank does not exceed $\tau_{\max}$.

\textbf{Straggler Impact \& Fault Recovery:} Synchronous models require global checkpoint restoration upon failure, incurring high storage I/O overhead to reload state tensors across thousands of nodes. Empirical telemetry from Meta's 16,000-H100 LLaMA-3 run attributes 78\% of training interruptions to hardware faults, while Alibaba's C4 cluster reports that 82.5\% of single-node errors manifest as cluster-wide collective timeouts~\cite{duan2024efficienttraininglargelanguage}. To mitigate this, production frameworks decouple persistence via \textit{asynchronous snapshot pipelining}, copying states rapidly from GPU HBM to host DRAM before flushing checkpoints to distributed storage in the background~\cite{duan2024efficienttraininglargelanguage}.
```

---

### 1.4 Replace "Exponential" Straggler Degradation with Exact Tail Probability (Section 4.3)
* **Issue:** Extreme-value tail latency does not degrade throughput "exponentially." The exact probability that *at least one* worker experiences a transient delay is $1 - (1 - p)^K$.

**Before:**
```latex
As rank counts scale ($K > 10{,}000$), the probability that at least one device experiences a transient delay (thermal throttling, OS jitter, PCIe retries) approaches $1$, causing $p_{99.9}$ tail latency to degrade cluster throughput exponentially.
```

**After:**
```latex
If each worker independently experiences a transient delay (e.g., thermal throttling, OS jitter, or PCIe retries) with probability $p$ per step, the probability that at least one rank stalls the cluster barrier is $P(\text{straggler}) = 1 - (1 - p)^K$. As rank counts exceed $K > 10{,}000$, $P(\text{straggler}) \to 1$, causing $p_{99.9}$ tail latency to severely degrade cluster throughput at scale~\cite{duan2024efficienttraininglargelanguage}.
```

---

### 1.5 Qualify the $1.5\times$ ZeRO-3 Communication Overhead Claim (Section 4.3)
* **Issue:** Calling $1.5\times$ an "absolute" penalty ignores hierarchical/quantized optimizations (e.g., ZeRO++), and higher communication volume only degrades throughput when unoverlapped with compute.

**Before:**
```latex
This derivation proves that ZeRO-3 incurs an absolute \textbf{$1.5\times$ communication volume penalty} over standard DP, demonstrating that aggressive state sharding without fine-grained overlap scheduling severely degrades throughput~\cite{Zhu_2025, ZENG2025100174}.
```

**After:**
```latex
Under standard unquantized collectives, ZeRO-3 incurs a \textbf{$1.5\times$ communication volume overhead} over vanilla DP, demonstrating that aggressive state sharding can shift workloads from compute-bound to communication-bound unless paired with hierarchical sharding or fine-grained overlap scheduling~\cite{Zhu_2025, ZENG2025100174, duan2024efficienttraininglargelanguage}.
```

---

## Priority 2: Factual Attribution, Contradictions & Table Fixes

### 2.1 Fix Citation Attribution & Model Sizes in Introduction (Section 1.1)
* **Issue:** The 30.84M GPU hours figure for LLaMA-3.1 405B is reported in Mist (`Zhu_2025`, Section 1), whereas Duan et al. (`duan2024efficienttraininglargelanguage`) reports LLaMA-3 taking 54 days on 16K H100s. Additionally, Mist evaluates `1.3B–22B` models (not `7B–22B`) and does not report an explicit `25%–35%` enterprise MFU range.

**Before:**
```latex
For example, pretraining Meta's LLaMA-3.1 405B required $\approx$30.84 million GPU hours across 16,000 NVIDIA H100 GPUs (80\,GB HBM3) over 15+ trillion tokens~\cite{duan2024efficienttraininglargelanguage}. Despite cutting-edge hardware, production deployments achieve only 38\%--41\% Model FLOPs Utilization (MFU), while unoptimized enterprise baselines (7B--22B models on 32 GPUs) achieve 25\%--35\% MFU~\cite{Zhu_2025}.
```

**After:**
```latex
For example, pretraining Meta's LLaMA-3.1 405B required $\approx$30.84 million GPU hours across 16,000 NVIDIA H100 GPUs (80\,GB HBM3) over 54 days~\cite{Zhu_2025, duan2024efficienttraininglargelanguage}. Despite cutting-edge hardware, production deployments achieve only 38\%--41\% Model FLOPs Utilization (MFU)~\cite{duan2024efficienttraininglargelanguage}, while smaller multi-node deployments (1.3B--22B models on 32 GPUs) suffer substantial utilization losses without joint memory-parallelism co-optimization~\cite{Zhu_2025}.
```

---

### 2.2 Distinguish Time Reduction (%) from Speedup ($\times$) in Table 2 (Section 3.1)
* **Issue:** `86.46%`, `58.53%`, and `31.17%` are relative **training time reductions** ($\frac{T_{\text{base}} - T_{\text{PGCS}}}{T_{\text{base}}}$), not speedups. The true speedups ($\frac{T_{\text{base}}}{T_{\text{PGCS}}}$) are **$7.39\times$**, **$2.41\times$**, and **$1.45\times$**.

**Before:**
```latex
        \textbf{Simulated 10T-Token Scale-Out Benchmark} (Batch size $10^7$ tokens)                                            &
        Arbitrary Multi-DC WAN Topology (500\,Gbps -- 1\,Tbps dynamic links)                                                   &
        Cuts total training time from 3,213 days (PS), 1,049 days (Ring), and 632 days (Tree) down to \textbf{435 days}.       &
        \textbf{86.46\%} speedup over PS, \textbf{58.53\%} over Ring \texttt{AllReduce}, and \textbf{31.17\%} over Aggregation Tree~\cite{ParallelGradientComputationandSynchronization}.                                                       \\
```

**After:**
```latex
        \textbf{Simulated 10T-Token Scale-Out Benchmark} (Batch size $10^7$ tokens)                                            &
        Arbitrary Multi-DC WAN Topology (500\,Gbps -- 1\,Tbps dynamic links)                                                   &
        Cuts total training time from 3,213 days (PS), 1,049 days (Ring), and 632 days (Tree) down to \textbf{435 days}.       &
        \textbf{86.46\%} time reduction (\textbf{$7.39\times$} speedup) over PS, \textbf{58.53\%} (\textbf{$2.41\times$}) over Ring \texttt{AllReduce}, and \textbf{31.17\%} (\textbf{$1.45\times$}) over Aggregation Tree~\cite{ParallelGradientComputationandSynchronization}. \\
```

---

### 2.3 Resolve Contradiction on PGCS Heterogeneity (Section 4.1)
* **Issue:** Section 3.1 notes that PGCS handles heterogeneous GPU hardware via proportional local batching, whereas Section 4.1 claims PGCS breaks down on "heterogeneous accelerator clusters." The actual limitation is **model architecture homogeneity** across expert replicas (for in-place buffer swapping), not hardware homogeneity.

**Before:**
```latex
(3)~\textbf{Architectural Homogeneity Requirements}: PGCS requires structural architectural homogeneity across distributed worker sites. This structural assumption breaks down on dynamic sparse Mixture-of-Experts (MoE) models (where token routing generates unpredictable layer compute loads) or heterogeneous accelerator clusters.
```

**After:**
```latex
(3)~\textbf{Expert Model Homogeneity Requirements}: While PGCS accommodates heterogeneous site compute via proportional batch sizing, its zero-overhead buffer swapping assumes identical model architectures and tensor shapes across concurrent experts. This requirement breaks down for dynamic sparse Mixture-of-Experts (MoE) layers (where token routing creates unpredictable per-step compute loads) or multi-stage pipelines pairing models of different sizes (e.g., multi-modal encoders or RLHF actor-critic setups).
```

---

## Priority 3: Structural Addition (Comparative Synthesis)

### 3.1 Add Direct Comparative Synthesis of Mist vs. PGCS (End of Section 4.3 or New Section 4.4)
* **Issue:** Currently, Mist and PGCS are summarized and critiqued independently without a direct comparison explaining how they complement each other across the distributed stack.
* **Action:** Insert a concise comparative paragraph (and optional comparison table) right before `Proposed Evaluation Framework` in Section 4.

**Suggested Addition (Insert before `\subsection{Proposed Evaluation Framework}`):**
```latex
\subsection{Comparative Synthesis: Intra-Cluster vs. Cross-Datacenter Co-Design}
\label{subsec:comparative_synthesis}
Rather than competing directly, Mist and PGCS target complementary tiers of the distributed training hierarchy. Mist optimizes \textit{intra-cluster} execution (tens of GPUs over NVLink or PCIe), addressing per-device HBM limits through symbolic profiling, fractional CPU offloading, and 4-stream CUDA overlap~\cite{Zhu_2025}. Conversely, PGCS addresses \textit{inter-datacenter} synchronization across high-latency, bandwidth-constrained WAN links by decoupling local Rail-only reductions from multi-tree WAN collectives and overlapping synchronization across alternating domain experts~\cite{ParallelGradientComputationandSynchronization}. In principle, a hierarchical distributed system could deploy Mist within each datacenter to maximize local accelerator MFU while relying on PGCS to orchestrate cross-site WAN synchronization, though coordinating Mist's per-layer offloading schedules with PGCS's expert buffer swapping would introduce additional host-memory and scheduling contention.
```

---

## Priority 4: Prose Polish, Formatting & Bibliography Cleanup

### 4.1 Clean Up Title, Citations, Punctuation, and `\paragraph` Headings
* **Title (`\title`):** Remove the course code prefix to eliminate the double-colon (`CSCI 652: ...: ...`).
* **Equation (1) (`subsec:distributed_coordination`):** Move `\cite{ParallelGradientComputationandSynchronization}` into the introductory sentence so `[3].` does not render floating on a blank line below the equation.
* **Section 1.2 (Item 1):** Fix dangling modifier where stored tensors appear to "terminate" in the loss.
* **Section 1.3 (Sentence 1):** Avoid using $b_i$ for both the microbatch object and its scalar size.
* **Section 2.1 (Sentence 1):** Add missing period after `($DP \times TP \times PP \times SP \times EP$)`.
* **Section 2.2 (Lead-in):** Remove duplicate "hardware degradation."
* **Section 2.3 (Items 1 & 2):** Standardize colons after bold lead-ins (`($TP=2$):`, `($PP=2$):`, `($DP=2$):`).
* **Section 3.2 (`\paragraph` headings):** Replace `\paragraph{...}` with `\textbf{...}` to eliminate `3.2.0.1 ... .:` double punctuation in `IEEEtran` (`compsoc`), add missing period after `($h_c$)`, and fix the sentence fragment before Equation (5).
* **Table 4 (`tab:evaluation_framework`):** Replace the awkward integral in Row 6 with $T_{\text{loss}} = \min \{ t \mid \mathcal{L}(W_t) \le \mathcal{L}_{\text{target}} \}$.

**Before (`\title`):**
```latex
\title{CSCI 652: Distributed Training of Large Language Models: Architectures, Parallelism, and Communication Challenges}
```
**After (`\title`):**
```latex
\title{Distributed Training of Large Language Models: Architectures, Parallelism, and Communication Challenges}
```

**Before (Section 1.2, Item 1 & Section 1.3, Sentence 1):**
```latex
(1)~\textbf{Forward Execution Phase}: Input token sequences propagate through stacked Transformer layers, executing Multi-Head Attention (MHA) or Grouped-Query Attention (GQA) and Feed-Forward Networks (FFNs). Intermediate activation tensors are stored in HBM for backpropagation, terminating in a cross-entropy loss computation.
...
When scaling execution across $K$ independent data-parallel workers, each replica processes a distinct microbatch $b_i$, producing divergent local gradient matrices $\mathbf{g}_i$.
```
**After:**
```latex
(1)~\textbf{Forward Execution Phase}: Input token sequences propagate through stacked Transformer layers, executing Multi-Head Attention (MHA) or Grouped-Query Attention (GQA) and Feed-Forward Networks (FFNs), terminating in a cross-entropy loss computation while intermediate activations are stored in HBM for backpropagation.
...
When scaling execution across $K$ independent data-parallel workers, each replica processes a distinct microbatch, producing divergent local gradient matrices $\mathbf{g}_i$.
```

**Before (Equation 1):**
```latex
Over the total aggregate batch size $B_{\text{total}} = \sum_{j=1}^{K} b_j$, the global target gradient is rigorously formulated as:
\begin{equation}
    \mathbf{g}_{\text{global}} = \sum_{i=1}^{K} \left( \frac{b_i}{B_{\text{total}}} \right) \mathbf{g}_i \label{eq:weighted_grad}
\end{equation}~\cite{ParallelGradientComputationandSynchronization}.
```
**After:**
```latex
Over the total aggregate batch size $B_{\text{total}} = \sum_{j=1}^{K} b_j$, the global target gradient is formulated as~\cite{ParallelGradientComputationandSynchronization}:
\begin{equation}
    \mathbf{g}_{\text{global}} = \sum_{i=1}^{K} \left( \frac{b_i}{B_{\text{total}}} \right) \mathbf{g}_i. \label{eq:weighted_grad}
\end{equation}
```

**Before (Section 2.2 & Section 2.3):**
```latex
\textbf{Dynamic Load Balancing Under Degradation:} Heterogeneous hardware performance, thermal throttling, and hardware degradation disrupt execution symmetry.
...
(1)~\textbf{Intra-Socket NVLink Domain ($TP=2$)}; Intra-layer tensor parallel ranks...
(2)~\textbf{Inter-Socket / Intra-Node P2P Domain ($PP=2$)} Pipeline stage boundaries...
```
**After:**
```latex
\textbf{Dynamic Load Balancing Under Degradation:} Heterogeneous hardware capabilities, thermal throttling, and transient component faults disrupt execution symmetry.
...
(1)~\textbf{Intra-Socket NVLink Domain ($TP=2$)}: Intra-layer tensor parallel ranks...
(2)~\textbf{Inter-Socket / Intra-Node P2P Domain ($PP=2$)}: Pipeline stage boundaries...
```

**Before (Section 3.2 Headings & Equations 4–5):**
```latex
\paragraph{The Three Core Architectural Contributions of Mist.}
...
(3)~\textbf{Imbalance-Aware Hierarchical Auto-Tuner}: Mist decouples optimization into intra-stage dual-objective tuning and inter-stage Mixed Integer Linear Programming (MILP) connected via Pareto frontier sampling, explicitly capturing execution variability between boundary microbatches ($i_c$) and stable intermediate microbatches ($h_c$)

\paragraph{Mathematical Formulations of Mist Auto-Tuning.}
Mist formulates an \textbf{Inter-Stage MILP} across $L$ pipeline stages and $V$ microbatches to determine layer partitioning and GPU mesh $(g_c, m_c)$ against stable latency $h_c$, checkpoint count $k_c$, and boundary delta latency $i_c$:
\begin{equation}
    \min_{1 \le c \le L, \, k_c, \, (g_c, m_c)} \left\{ (V - 1) \cdot \max_{1 \le c \le L}\{h_c\} + \sum_{c=1}^{L} h_c + \max_{1 \le c \le L} \left( i_c - \sum_{1 \le u < c} h_u \right) \right\}
\end{equation}
Coupled with an \textbf{Intra-Stage Dual-Objective} problem optimizing candidate strategy tuple $l$ ($DP, TP, PP$), ZeRO level $u$, and offload ratio $r$ via Pareto sampling parameter $t \in [0, 1]$:
```
**After:**
```latex
\noindent\textbf{The Three Core Architectural Contributions of Mist.}
...
(3)~\textbf{Imbalance-Aware Hierarchical Auto-Tuner}: Mist decouples optimization into intra-stage dual-objective tuning and inter-stage Mixed Integer Linear Programming (MILP) connected via Pareto frontier sampling, explicitly capturing execution variability between boundary microbatches ($i_c$) and stable intermediate microbatches ($h_c$).

\noindent\textbf{Mathematical Formulations of Mist Auto-Tuning.}
Mist formulates an \textbf{Inter-Stage MILP} across $L$ pipeline stages and $V$ microbatches to determine layer partitioning and GPU mesh $(g_c, m_c)$ given stable latency $h_c$, checkpoint count $k_c$, and boundary delta latency $i_c$:
\begin{equation}
    \min_{1 \le c \le L, \, k_c, \, (g_c, m_c)} \left\{ (V - 1) \cdot \max_{1 \le c \le L}\{h_c\} + \sum_{c=1}^{L} h_c + \max_{1 \le c \le L} \left( i_c - \sum_{1 \le u < c} h_u \right) \right\}.
\end{equation}
This inter-stage solver is coupled with an \textbf{Intra-Stage Dual-Objective} formulation that optimizes candidate strategy tuple $l$ ($DP, TP, PP$), ZeRO level $u$, and offload ratio $r$ via Pareto sampling parameter $t \in [0, 1]$:
```

**Before (Table 4, Row 6):**
```latex
        \textbf{Time-to-Target-Loss}                                                                                                             &
        $T_{\text{loss}} = \int_{0}^{t_{\text{target}}} dt \quad \text{such that } \mathcal{L}(W) \le \mathcal{L}_{\text{target}}$               &
        Wall-clock time to reach target convergence.                                                                                                                                                      \\
```
**After:**
```latex
        \textbf{Time-to-Target-Loss}                                                                                                             &
        $T_{\text{loss}} = \min \{ t \mid \mathcal{L}(W_t) \le \mathcal{L}_{\text{target}} \}$                                                   &
        Wall-clock time to reach target convergence.                                                                                                                                                      \\
```

---

### 4.2 Expand `ref.bib` with Foundational Primary Citations
* **Issue:** Only 4 works are cited in `ref.bib`, while systems like Megatron-LM, ZeRO, GPipe, PipeDream, Alpa, Aceso, AdamW, and FlashAttention-2 are named directly in the prose.
* **Action:** Append these primary BibTeX entries to `ref.bib` and cite them where those systems are introduced (note: check with your instructor if strict 4-source rules apply, or cite them as foundational background references).

```bibtex
@inproceedings{rajbhandari2020zero,
  title     = {{ZeRO}: Memory Optimizations Toward Training Trillion Parameter Models},
  author    = {Rajbhandari, Samyam and Rasley, Jeff and Ruwase, Olatunji and He, Yuxiong},
  booktitle = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC20)},
  pages     = {1--16},
  year      = {2020}
}

@inproceedings{narayanan2021megatron,
  title     = {Efficient Large-Scale Language Model Training on {GPU} Clusters Using {Megatron-LM}},
  author    = {Narayanan, Deepak and Shoeybi, Mohammad and Casper, Jared and LeGresley, Patrick and Patwary, Mostofa and Korthikanti, Vijay and Vainbrand, Dmitri and Kashinkunti, Prethvi and Bernauer, Julie and Catanzaro, Bryan and Phanishayee, Amar and Zaharia, Matei},
  booktitle = {Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC21)},
  pages     = {1--15},
  year      = {2021}
}

@inproceedings{huang2019gpipe,
  title     = {{GPipe}: Efficient Training of Giant Neural Networks using Pipeline Parallelism},
  author    = {Huang, Yanping and Cheng, Youlong and Bapna, Ankur and Firat, Orhan and Chen, Dehao and Chen, Mia and Lee, HyoukJoong and Ngiam, Jiquan and Le, Quoc V and Wu, Yonghui and Chen, Zhifeng},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  year      = {2019}
}

@inproceedings{zheng2022alpa,
  title     = {Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning},
  author    = {Zheng, Lianmin and Li, Zhuohan and Zhang, Hao and Zhuang, Yonghao and Chen, Zhifeng and Huang, Yanping and Wang, Yida and Xu, Yuanzhong and Zhuo, Danyang and Xing, Eric P and Gonzalez, Joseph E and Stoica, Ion},
  booktitle = {16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)},
  pages     = {559--578},
  year      = {2022}
}

@inproceedings{loshchilov2019adamw,
  title     = {Decoupled Weight Decay Regularization},
  author    = {Loshchilov, Ilya and Hutter, Frank},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019}
}
```