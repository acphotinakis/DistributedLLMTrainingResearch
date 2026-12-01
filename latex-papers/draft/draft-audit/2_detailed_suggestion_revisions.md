# **Detailed technical revision recommendations**

The most important improvement is to make the paper distinguish between **what is mathematically guaranteed, what is true under particular assumptions, and what is an empirical observation.**

This distinction is especially important in distributed LLM training because optimizer behavior, pipeline execution, and heterogeneous hardware introduce assumptions that can materially change the conclusions.

Below are the revisions I would recommend, organized by technical topic. I have included corrected mathematical formulations, explanations of the underlying issues, and suggested replacement passages that the author can adapt.

*Note:* I can identify the relevant technical corrections, but the PDF's text is not currently readable through the file retrieval interface. I therefore won't invent page numbers or claim that a particular displayed equation is incorrect. These recommendations should be checked against the corresponding sections of the manuscript.

## **1. Correct the optimizer equations and terminology**

High priority

This is one of the most important areas to address because optimizer equations are foundational to the paper's discussion of distributed training.

### **1.1 Distinguish SGD, momentum SGD, Adam, and AdamW**

A common academic imprecision is treating Adam and AdamW as interchangeable or describing Adam as simply SGD with adaptive learning rates.

They are related, but their update rules are different.

**Standard stochastic gradient descent**

For parameters \\(\theta_t\\), learning rate \\(\eta\\), and stochastic gradient \\(g_t\\):

\\[ \theta\_{t+1}=\theta_t-\eta g_t \\]

**Momentum SGD**

\\[ m_t=\beta m\_{t-1}+g_t \\]

\\[ \theta\_{t+1}=\theta_t-\eta m_t \\]

Here, \\(\beta\\) controls the contribution of the previous momentum estimate.

**Adam**

Adam maintains first- and second-moment estimates:

\\[ m_t=\beta_1m\_{t-1}+(1-\beta_1)g_t \\]

\\[ v_t=\beta_2v\_{t-1}+(1-\beta_2)g_t^2 \\]

The bias-corrected estimates are:

\\[ \hat m_t=\frac{m_t}{1-\beta_1^t} \\]

\\[ \hat v_t=\frac{v_t}{1-\beta_2^t} \\]

The parameter update is:

\\[ \theta\_{t+1}= \theta_t-\eta \frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} \\]

The square operation and square root are element-wise.

**AdamW**

AdamW decouples weight decay from the gradient-based adaptive update:

\\[ \theta\_{t+1}= \theta_t-\eta \left( \frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} +\lambda\theta_t \right) \\]

This formulation assumes the common AdamW convention in which weight decay is applied separately to the adaptive gradient update.

### **1.2 Explain why this distinction matters for distributed training**

The paper should explain that distributed optimization is not simply about distributing gradients.

It also involves distributing or synchronizing optimizer state.

For Adam, each parameter typically requires:

- The parameter itself.
- A first-moment estimate.
- A second-moment estimate.
- Potentially additional master-precision parameter storage.

This creates substantial memory requirements.

The paper should connect this to ZeRO-style optimizer-state partitioning.

Suggested addition to the optimizer discussion

**Suggested replacement paragraph**

Unlike conventional SGD, adaptive optimizers such as Adam maintain additional state for each model parameter, including first- and second-moment estimates. Consequently, the memory footprint of training extends beyond model parameters and gradients. In large-scale distributed training, optimizer states can represent a substantial fraction of total GPU memory consumption. Techniques such as optimizer-state partitioning reduce this overhead by distributing state across multiple workers, although they introduce additional communication requirements when optimizer updates are performed. The distinction between Adam and AdamW is also relevant because AdamW applies weight decay independently of the adaptive gradient calculation, rather than incorporating it directly into the gradient.

### **1.3 Clarify gradient averaging**

The paper should explicitly state how gradients are aggregated across workers.

For synchronous data-parallel training with \\(N\\) workers:

\\[ g_t = \frac{1}{N} \sum\_{i=1}^{N}g_t^{(i)} \\]

where each worker computes:

\\[ g_t^{(i)} = \frac{1}{B_i} \sum\_{j=1}^{B_i} \nabla\_\theta \ell(\theta_t;x\_{ij}) \\]

If all workers have equal batch sizes, the simple average is appropriate.

However, when batch sizes differ, an unweighted average of worker gradients is generally not equivalent to averaging across all examples.

The correct sample-weighted aggregation is:

\\[ g_t = \frac{\sum\_{i=1}^{N} B_i g_t^{(i)}} {\sum\_{i=1}^{N}B_i} \\]

This distinction becomes particularly important in heterogeneous environments where workers process different amounts of data.

**Revision recommendation:** Include a brief explanation of synchronous versus asynchronous gradient aggregation and state which model the paper assumes when deriving its communication costs.

## **2. Make pipeline-parallel scheduling assumptions explicit**

High priority

Pipeline parallelism is another area where the paper needs stronger precision.

The main issue is that pipeline efficiency is not an intrinsic property of pipeline parallelism. It depends on the scheduling strategy, number of pipeline stages, microbatch count, stage balance, and synchronization requirements.

### **2.1 Distinguish pipeline schedules**

The author should explicitly differentiate between at least three scheduling approaches.

[Pipeline Parallelism: Stages, Micro-Batching, GPipe, 1F1B - Interactive | Michael Brenndoerfer | Michael Brenndoerfer](https://images.openai.com/static-rsc-4/DfbYTRYqWB06QSD6VvnoSFdvjoZMOjGzJHb0Ry92gXrsLEs-AnBv4EtLHv1jDjtzG-OnsegbTDVNSZGlwRtfsSfl8i5wwvh2tc8gMX8GEum3MZVFxXKjWiDBUzgbzBJe58h70OZMu_9AN5F9nz58XBo1Q0C1TeMFQ3nMk1og5e8?purpose=inline)

**GPipe**

Divides a batch into microbatches, executes forward passes through the pipeline, and then executes backward passes. This uses a flush-based schedule and generally requires retaining intermediate activations until backward computation.

[QuintNet — A 3D distributed Training Library | by Shuklashashankshekhar | Medium](https://images.openai.com/static-rsc-4/LI3QJHqJY3tlrCgid5iRh-8OWiW0u9uEyl5zKF6Xv20RM60NeU3RifCz5NLj5UJQIqPmtDgxOIcDXt_lZgDcOEgMJtd_nHbnl6MpfwhhuoGjAQlCaxpUG_tdHRHHHBRdiyEVNpBHGgqVkcmDnt6UCwfLKZ_ffnBkhPeXkAA8DUI?purpose=inline)

**1F1B (one forward, one backward)**

Interleaves forward and backward operations after pipeline warm-up. It can reduce activation memory requirements relative to all-forward-then-backward execution, depending on the schedule and implementation.

[How to Train Really Large Models on Many GPUs? | Lil'Log](https://images.openai.com/static-rsc-4/WkFoom1Bc77Tj5PUMGmTWnZyvayeIOP0FfuinQl69sb36Gmp3BFXM4BtAwaDJ_vPEG4yCpYGy_lf0xSDVenNlsMCcwTrbUxiRuiPGnMv6jPuvkO5rnWsSQbrBpwXiP-rwR6_fnON4yBXM5wZEANKAog3nYdpyaep-qYuAGbEviw?purpose=inline)

**Interleaved pipeline parallelism**

Uses multiple virtual stages per physical device to improve utilization, potentially reducing pipeline bubbles at the cost of more complex scheduling and communication.

The manuscript should not discuss pipeline scheduling as if all implementations exhibit identical utilization and memory behavior.

### **2.2 Correct the pipeline bubble formula**

For a simple pipeline with:

- \\(P\\) physical pipeline stages.
- \\(M\\) microbatches.
- Equal stage execution times.
- A non-interleaved, flush-based schedule.

A commonly used idealized pipeline utilization expression is:

\\[ U=\frac{M}{M+P-1} \\]

The corresponding bubble fraction is:

\\[ B=\frac{P-1}{M+P-1} \\]

For large \\(M\\), utilization approaches one.

However, this expression is an idealized approximation, not a universal formula for all pipeline schedules.

For example, interleaved scheduling can change the bubble overhead, while unequal stage execution times can make the actual utilization substantially worse.

### **2.3 Discuss stage imbalance**

Suppose a pipeline contains four stages with execution times:

\\[ T=[10,10,10,20]\text{ ms} \\]

The fourth stage is the bottleneck.

Even if the first three stages finish their work quickly, the pipeline throughput is constrained by the slowest stage.

A useful idealized approximation for steady-state throughput is:

\\[ R \approx \frac{1}{\max_i T_i} \\]

where \\(T_i\\) is the execution time of stage \\(i\\).

This excludes communication, synchronization, and resource contention.

The author should therefore avoid claiming that distributing a model across \\(P\\) GPUs automatically produces a \\(P\\)-fold speedup.

### **2.4 Explain weight-version consistency**

Another subtle issue is the interaction between pipeline scheduling and optimizer updates.

In some pipeline schedules, different microbatches may encounter different parameter versions. This is commonly called *weight staleness*.

The author should explain:

- Whether all microbatches use the same parameter version.
- When optimizer updates occur.
- Whether weight staleness is possible.
- Whether the scheduling algorithm uses weight-version management or parameter synchronization.

This is particularly important when discussing PipeDream and asynchronous pipeline execution.

**Suggested replacement paragraph**

Pipeline-parallel training introduces scheduling dependencies that influence both device utilization and optimization semantics. In flush-based schedules, forward and backward passes are organized around microbatches, with pipeline warm-up and drain periods contributing to idle time. Under idealized assumptions of equally balanced stages and a non-interleaved schedule, utilization can be approximated by \\(M/(M+P-1)\\), where \\(M\\) represents the number of microbatches and \\(P\\) the number of pipeline stages. However, this estimate does not account for communication overhead, unequal stage execution times, or scheduling-specific effects. Furthermore, asynchronous pipeline execution may introduce weight staleness if different microbatches use different parameter versions. Consequently, pipeline efficiency must be evaluated alongside its scheduling and optimization semantics.

## **3. Qualify convergence guarantees and optimization claims**

High priority

This is arguably the most important academic issue.

A paper discussing distributed training should be very careful with statements such as:

- Distributed SGD converges to the same solution as centralized SGD.
- Increasing the number of workers improves convergence.
- Gradient averaging guarantees convergence.
- Asynchronous training converges despite stale gradients.
- Data heterogeneity causes divergence.

These statements are not universally true.

### **3.1 Distinguish convergence from optimization equivalence**

The author should separate three concepts:

| Concept                  | Meaning                                                                             |
| ------------------------ | ----------------------------------------------------------------------------------- |
| Optimization equivalence | Two procedures produce equivalent parameter updates under specified conditions.     |
| Convergence              | An algorithm approaches a solution or stationary point under specified assumptions. |
| Empirical stability      | An algorithm performs consistently in observed experiments.                         |

For example, synchronous data-parallel SGD can produce the same gradient as centralized mini-batch SGD if:

1. All workers begin with identical parameters.
2. They evaluate gradients at the same parameter version.
3. They collectively process the same effective batch.
4. Gradients are aggregated correctly.
5. The same optimizer update is applied.

This does not mean that every distributed training implementation is mathematically equivalent to centralized training.

### **3.2 Introduce the global objective function**

The paper should formally define the optimization problem.

For \\(N\\) workers with local datasets \\(D_i\\), define:

\\[ F_i(\theta)= \frac{1}{|D_i|} \sum\_{x\in D_i}\ell(\theta;x) \\]

The global objective is:

\\[ F(\theta)= \sum\_{i=1}^{N}p_iF_i(\theta) \\]

where:

\\[ p_i=\frac{|D_i|}{\sum\_{j=1}^{N}|D_j|} \\]

This formulation assumes that each worker's dataset contributes according to its sample count.

It is useful because it makes the distinction between homogeneous and heterogeneous data distributions mathematically explicit.

The aggregated gradient is:

\\[ \nabla F(\theta)= \sum\_{i=1}^{N}p_i\nabla F_i(\theta) \\]

When all workers have equal-sized datasets, \\(p_i=1/N\\).

### **3.3 Explain the assumptions behind convergence guarantees**

If the author discusses convergence of distributed SGD, I recommend explicitly identifying the following assumptions.

**Assumption A: Smoothness**

The objective function is \\(L\\)-smooth:

\\[ \\|\nabla F(x)-\nabla F(y)\\| \leq L\\|x-y\\| \\]

This limits how quickly the gradient can change.

**Assumption B: Bounded stochastic gradient variance**

\\[ \mathbb{E} \left[ \\|g_i(\theta)-\nabla F_i(\theta)\\|^2 \right] \leq \sigma^2 \\]

This assumes that stochastic gradient estimates have bounded variance.

**Assumption C: Bounded data heterogeneity**

A common formulation is:

\\[ \sum\_{i=1}^{N}p_i \\|\nabla F_i(\theta)-\nabla F(\theta)\\|^2 \leq \zeta^2 \\]

Here, \\(\zeta^2\\) measures the disagreement between local and global gradients.

**Assumption D: Controlled learning rate**

Convergence results usually impose restrictions on the learning rate, often depending on smoothness, variance, and the number of local updates.

These assumptions are not interchangeable. A theorem proved under strong convexity does not automatically establish the same result for a nonconvex neural network objective.

### **3.4 Distinguish convex and nonconvex convergence**

This distinction is particularly important for LLM training.

For strongly convex objectives, certain SGD variants can achieve convergence to a unique global minimizer under suitable assumptions.

For general nonconvex objectives, the typical guarantee is weaker: convergence toward a stationary point, often expressed through a bound on the expected squared gradient norm.

For example, a generic nonconvex convergence result may take the form:

\\[ \frac{1}{T} \sum\_{t=0}^{T-1} \mathbb{E} \left[ \\|\nabla F(\theta_t)\\|^2 \right] \leq \mathcal{O}\left(\frac{1}{\sqrt{T}}\right) \\]

This is an illustrative rate, not a universal guarantee. Its precise form depends on the algorithm, assumptions, and learning-rate schedule.

The author should avoid saying that distributed LLM training is guaranteed to reach a global optimum.

### **3.5 Address asynchronous optimization separately**

Asynchronous optimization introduces another source of error: stale gradients.

Instead of evaluating a gradient at the current parameters \\(\theta_t\\), a worker might compute:

\\[ g_i(\theta\_{t-\tau_i}) \\]

where \\(\tau_i\\) is the gradient's delay.

The update becomes:

\\[ \theta\_{t+1}= \theta_t-\eta_tg_i(\theta\_{t-\tau_i}) \\]

The delay can affect optimization stability and convergence.

The author should discuss:

- Whether delays are bounded.
- Whether learning rates account for stale gradients.
- Whether workers update shared parameters asynchronously.
- Whether the algorithm guarantees convergence under the specified delay model.
- Whether stale gradients are an acceptable approximation or a source of optimization error.

This also creates an important connection to pipeline parallelism.

In particular, PipeDream uses weight-version management to ensure that the backward pass uses the corresponding forward-pass weights, even when different microbatches use different versions of model parameters. This is more precise than simply describing its training as asynchronous.

### **3.6 Add a distinction between optimizer-specific and algorithm-specific guarantees**

One particularly important correction:

**A convergence guarantee for SGD does not automatically apply to Adam or AdamW.**

Adam has its own convergence analysis and known limitations under certain theoretical settings. The original Adam paper establishes results in an online convex optimization framework, while subsequent work identified cases where the original algorithm can fail to converge.

The paper should therefore avoid transferring convergence claims from SGD to Adam without a supporting theorem.

Useful references:

- Adam: A Method for Stochastic Optimization — [Original paper](https://arxiv.org/abs/1412.6980?utm_source=chatgpt.com).
- On the Convergence of Adam and Beyond — worth adding to the bibliography for the limitations of Adam.
- [ICML research on decentralized SGD and data heterogeneity](https://icml.cc/media/icml-2022/Slides/17883.pdf?utm_source=chatgpt.com#page=11) — an example of convergence results that explicitly state their assumptions.

**Suggested replacement paragraph**

The convergence properties of distributed optimization depend on the assumptions governing the objective function, gradient estimates, communication model, and update synchronization. Under synchronous data-parallel training, gradient aggregation can reproduce the gradient of an equivalent centralized mini-batch objective when workers evaluate gradients at identical parameter values and their contributions are weighted consistently. However, this equivalence does not automatically extend to asynchronous execution or training with local updates. In heterogeneous environments, differences between local objective functions can introduce additional gradient disagreement, while communication delays may cause workers to apply stale gradients. Consequently, convergence guarantees must be stated in relation to the specific optimization algorithm and its assumptions. For nonconvex objectives, such as those encountered in neural network training, theoretical results generally establish convergence toward stationary points rather than guarantees of reaching a global optimum.

## **4. Clarify the different meanings of heterogeneity**

High priority

I would make this a dedicated subsection rather than discussing heterogeneity as one general problem.

In distributed computing, heterogeneity can describe several fundamentally different phenomena.

Combining them without distinction can make the paper's argument ambiguous.

### **4.1 Separate the four primary forms**

[Hybrid system architecture with Intel+NVIDIA and AMD+ATI/AMD nodes  | Download Scientific Diagram](https://images.openai.com/static-rsc-4/rOvPdJFZycm-rLqsVS85U_1WAsl54XuPG_WCuV6tByFhZ9Ux-UwM-Bx-P1sdbLKBi-748t0YNg1GUXdcVhx-8YthJ64-D1vbcN2EHmN6nXLeQMyeSvZo8sh10FC6VstHFqutCMYKrFdRg81vif_ULcxR-rtG-V_RNNEtt33H8hk?purpose=inline)

**1. Hardware heterogeneity**

Differences in accelerator architecture, compute throughput, memory capacity, memory bandwidth, and supported numerical formats.

Example: combining GPUs with different compute capabilities and memory capacities.

[PPT - Optical Interconnects PowerPoint Presentation, free download - ID:2388491](https://images.openai.com/static-rsc-4/ziD304JW4XRb4PvzMlTBgbYlzUJc1aVP8uNd6R-ZzMGO32Rff0aR2-y159uR65XDOIYpX30rgEA6wOmcXviablKvW3oO0DFcksa1v7eOYrxknm5HQbgOHTuNjvTZmCiIiHktw6ZJSE692NlZ_Z3xh8DSebb4Ce4wa268aibGcF4?purpose=inline)

**2. Network heterogeneity**

Differences in bandwidth, latency, topology, congestion, and communication reliability.

Example: high-bandwidth intra-node GPU links combined with slower inter-node networking.

[Laboratório 9 - Allan M. de Souza](https://images.openai.com/static-rsc-4/_Ob-7-PuYETgc3UpzOPtgdaABPRhRCf0z2AE0vWw1X0J2mmplwYs-xHGcP21A3h1jQ17fr-D9i432T6r004Rq1qgMEWLXhloeCjmUHI8B6jVlNqb64EMGNzoJgvXd5E_985WRiDRSc_OueZSyk5tQ4Y8N5tObf2U37r6SUkVR7E?purpose=inline)

**3. Statistical or data heterogeneity**

Differences in data distributions, sample counts, label distributions, or local objective functions.

Example: workers training on different distributions of text or different data domains.

[Lingyun Yang | TRE @ Alibaba Group](https://images.openai.com/static-rsc-4/i_hH7eO5l3JVRUwVqfPPIyIuYSWYG7Z9qbEmAXr0oa_s629gplOEpjtVz91x0Xh8qRT8cxSNYtRjsqOnGd8FU4KBrtYWpHxQDthmTcfDZU3-OD96suazgm2xDhntHQSoe8515brEDLFGanzsdSJ_bwMdEkF4MxyystgvGkncP8Q?purpose=inline)

**4. System or workload heterogeneity**

Differences in available compute resources, competing workloads, worker availability, execution time, and resource contention.

Example: a GPU cluster where some workers are simultaneously serving inference requests.

### **4.2 Explain why these categories must not be conflated**

Consider two scenarios.

**Scenario A: Hardware heterogeneity**

Two workers have identical datasets and model parameters, but one GPU is twice as fast as the other.

This is a performance and scheduling problem.

It does not necessarily create statistical optimization bias.

**Scenario B: Statistical heterogeneity**

Two workers have identical GPUs, but their local datasets come from different probability distributions.

This can create disagreement between local and global gradients.

It is an optimization problem, not necessarily a hardware performance problem.

This distinction is crucial because different mitigation strategies are required.

| Heterogeneity | Main problem                 | Typical mitigation                       |
| ------------- | ---------------------------- | ---------------------------------------- |
| Hardware      | Unequal compute capabilities | Load balancing, adaptive partitioning    |
| Network       | Unequal communication costs  | Communication-aware scheduling           |
| Statistical   | Divergent local gradients    | Weighted aggregation, variance reduction |
| Workload      | Variable execution times     | Dynamic resource allocation, scheduling  |

### **4.3 Define heterogeneity mathematically where appropriate**

For statistical heterogeneity, the author can use:

\\[ \zeta^2(\theta)= \sum\_{i=1}^{N}p_i \\|\nabla F_i(\theta)-\nabla F(\theta)\\|^2 \\]

This provides a quantitative measure of local gradient disagreement.

For hardware heterogeneity, a simpler performance model might be:

\\[ T_i= T\_{\text{compute},i} + T\_{\text{communication},i} + T\_{\text{overhead},i} \\]

where the total stage execution time differs across workers.

These two measures describe different problems and should not be treated as equivalent.

### **4.4 Connect heterogeneity to Mist and PGCS**

This is especially relevant to the paper's discussion of Mist and PGCS.

The author should explain which form of heterogeneity each system addresses.

For example:

- Does Mist address differences in GPU performance, memory constraints, or communication?
- Does PGCS address network variability, geographically distributed resources, or cross-datacenter communication?
- Do either of them explicitly address statistical heterogeneity?
- Are their optimization assumptions identical?

The comparison should not imply that both systems solve the same heterogeneity problem simply because both operate in distributed environments.

A useful addition would be a comparison table:

| Dimension                 | Mist                | PGCS                |
| ------------------------- | ------------------- | ------------------- |
| Target environment        | Specify from source | Specify from source |
| Hardware heterogeneity    | Explicitly identify | Explicitly identify |
| Network heterogeneity     | Explicitly identify | Explicitly identify |
| Statistical heterogeneity | Explicitly identify | Explicitly identify |
| Scheduling strategy       | Explain             | Explain             |
| Optimization assumptions  | Explain             | Explain             |
| Primary bottleneck        | Explain             | Explain             |

The author must populate these entries from the original publications rather than infer capabilities from the systems' names or general descriptions.

**Suggested replacement paragraph**

Heterogeneity in distributed training encompasses several distinct sources of variability that should be considered separately. Hardware heterogeneity refers to differences in accelerator capabilities, including computational throughput and memory capacity, whereas network heterogeneity concerns variations in communication bandwidth, latency, and interconnect topology. Statistical heterogeneity, in contrast, arises when workers operate on different data distributions or local objective functions, potentially producing divergent gradient estimates. Finally, workload heterogeneity describes variations in resource availability and execution time caused by competing processes or changing system conditions. Although these factors can interact, they introduce different performance and optimization challenges and therefore require different mitigation strategies. A comprehensive distributed training system must account for the relevant forms of heterogeneity rather than treating them as a single problem.

## **5. Strengthen the relationship between communication cost and performance**

Medium-high priority

The paper should make sure its communication equations represent the actual distributed operations being discussed.

A common mistake is to discuss communication as a single overhead term without distinguishing the communication patterns of different parallelization strategies.

### **5.1 Distinguish communication patterns**

| Parallelization          | Communication pattern                                                    |
| ------------------------ | ------------------------------------------------------------------------ |
| Data parallelism         | Gradient synchronization, often using AllReduce                          |
| Tensor parallelism       | Frequent communication of intermediate activations and partial results   |
| Pipeline parallelism     | Activation and gradient transfers between adjacent stages                |
| Optimizer-state sharding | Parameter and optimizer-state exchanges, depending on the implementation |

The distinction matters because these operations have different communication frequencies, message sizes, and topology requirements.

### **5.2 Introduce a communication cost model**

A useful simplified model is the alpha-beta model:

\\[ T\_{\text{comm}}=\alpha+\beta n \\]

where:

- \\(\alpha\\) is communication startup latency.
- \\(\beta\\) is the time per transmitted byte.
- \\(n\\) is the message size in bytes.

For multiple communication operations:

\\[ T\_{\text{total comm}} \approx \sum\_{k=1}^{K}(\alpha_k+\beta_k n_k) \\]

This is a simplified model. It does not automatically capture contention, overlapping communication, topology effects, or collective-algorithm complexity.

For a ring AllReduce across \\(N\\) workers, one common approximation is:

\\[ T\_{\text{AllReduce}} \approx 2(N-1)\alpha+ 2\frac{N-1}{N}\frac{S}{B} \\]

where:

- \\(S\\) is the gradient message size.
- \\(B\\) is the effective network bandwidth.
- \\(\alpha\\) is the per-step startup latency.

The author should identify this specifically as a ring AllReduce model, not a universal AllReduce equation.

### **5.3 Explain communication-computation overlap**

An important omission in many distributed training discussions is the difference between total communication time and exposed communication time.

If communication overlaps with computation, then the effective iteration time is not necessarily:

\\[ T\_{\text{iteration}}= T\_{\text{compute}}+T\_{\text{communication}} \\]

An idealized perfectly overlapping model is:

\\[ T\_{\text{iteration}} \approx \max(T\_{\text{compute}},T\_{\text{communication}}) \\]

In practice, overlap is imperfect and depends on scheduling, available communication resources, dependencies, and implementation.

This distinction would strengthen the paper's discussion of why hardware-software co-design matters.

### **5.4 Connect this to the systems being reviewed**

The author should explain whether Mist and PGCS reduce:

- Total bytes transmitted.
- Number of communication operations.
- Communication latency.
- Communication contention.
- Exposed communication time.
- Synchronization frequency.

These are not equivalent performance improvements.

For instance, reducing communication volume does not necessarily improve runtime if the remaining communication is latency-bound or poorly overlapped.

## **6. Make the experimental evaluation more rigorous**

Medium-high priority

The paper's quantitative discussion should make it possible for a reader to understand exactly what is being measured.

I would recommend strengthening the evaluation methodology, particularly if the paper compares systems using published benchmark results.

### **6.1 Separate performance metrics**

The paper should distinguish the following:

| Metric                 | What it measures                                         |
| ---------------------- | -------------------------------------------------------- |
| Throughput             | Samples or tokens processed per second                   |
| Step time              | Time required for one training iteration                 |
| Time to convergence    | Time required to reach a specified optimization target   |
| GPU utilization        | Fraction of time GPUs are actively executing work        |
| Memory utilization     | Amount of accelerator memory consumed                    |
| Communication overhead | Time or resources spent communicating                    |
| Scaling efficiency     | How effectively additional resources improve performance |

For LLM training, tokens per second is often more informative than examples per second because sequence lengths can differ substantially.

### **6.2 Correct the scaling-efficiency interpretation**

If the paper discusses speedup, it should distinguish strong scaling from weak scaling.

**Strong scaling**

The total workload stays constant while the number of workers increases.

\\[ S(N)=\frac{T(1)}{T(N)} \\]

Parallel efficiency is:

\\[ E(N)=\frac{S(N)}{N} \\]

**Weak scaling**

The workload per worker stays constant as workers are added.

The total workload therefore increases with the number of workers.

The author should not compare strong-scaling and weak-scaling results as if they were directly interchangeable.

### **6.3 Address benchmark comparability**

When comparing Mist and PGCS, the author should explicitly identify differences in:

- GPU architecture and memory.
- Number of workers.
- Model architecture and parameter count.
- Batch size and sequence length.
- Optimizer.
- Training precision.
- Network topology.
- Dataset.
- Training duration.
- Baseline implementation.
- Whether measurements include initialization and checkpointing.

A system reporting a 2x speedup under one experimental configuration cannot automatically be described as universally faster than another system reporting a 1.5x speedup under different conditions.

### **6.4 Include limitations alongside reported results**

For every major performance claim, the author should answer:

1. What was the baseline?
2. What hardware was used?
3. What was the workload?
4. What metric improved?
5. Under what conditions did the improvement occur?
6. What trade-offs were introduced?

This would transform the evaluation from a collection of performance claims into a genuine comparative analysis.

## **7. Improve the distinction between theoretical contributions and empirical results**

Academic precision

This is a relatively small writing change that could substantially improve the credibility of the paper.

The author should classify statements into three categories.

| Claim type           | Appropriate language                  |
| -------------------- | ------------------------------------- |
| Mathematical theorem | "The authors prove that..."           |
| Experimental finding | "The experiments demonstrate that..." |
| Interpretation       | "These results suggest that..."       |

For example:

**Avoid**

"The proposed approach guarantees efficient distributed training under heterogeneous conditions."

**Prefer**

"The proposed approach improves training efficiency under the heterogeneous configurations evaluated by the authors. However, its effectiveness depends on the characteristics of the underlying hardware, communication topology, and workload."

The second statement is more academically defensible because it does not generalize beyond the evidence.

### **7.1 Avoid universal claims**

I would specifically look for wording such as:

- Always.
- Guarantees.
- Eliminates.
- Optimal.
- Fully solves.
- Ensures convergence.
- Removes communication overhead.

These terms should only remain when there is a mathematical proof or sufficiently precise experimental qualification.

### **7.2 Discuss trade-offs explicitly**

For each system, the author should identify what is improved and what is sacrificed.

For example:

| Optimization             | Potential benefit               | Potential cost           |
| ------------------------ | ------------------------------- | ------------------------ |
| More microbatches        | Reduced pipeline bubbles        | Scheduling overhead      |
| Gradient compression     | Reduced communication volume    | Approximation error      |
| Asynchronous updates     | Reduced synchronization waiting | Stale gradients          |
| Optimizer-state sharding | Lower per-GPU memory use        | Additional communication |
| Dynamic load balancing   | Better resource utilization     | Repartitioning overhead  |

This is particularly important for a paper whose central argument concerns hardware-software co-design.

## **8. Strengthen the bibliography and source attribution**

The author should verify that every mathematical claim is supported by the original publication rather than a secondary explanation.

I would prioritize these references:

**1. Adam**

Kingma and Ba, *Adam: A Method for Stochastic Optimization* (ICLR 2015).

[Read the original paper](https://arxiv.org/abs/1412.6980?utm_source=chatgpt.com)

Supports the Adam update equations, moment estimates, bias correction, and original theoretical analysis.

**2. AdamW**

Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (ICLR 2019).

[Read the original paper](https://arxiv.org/abs/1711.05101?utm_source=chatgpt.com)

Supports the distinction between L2 regularization and decoupled weight decay.

**3. GPipe**

Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism* (NeurIPS 2019).

[Read the original paper](https://arxiv.org/abs/1811.06965?utm_source=chatgpt.com)

Supports microbatching, pipeline scheduling, and pipeline utilization.

**4. PipeDream**

Narayanan et al., *PipeDream: Generalized Pipeline Parallelism for DNN Training* (SOSP 2019).

[Read the original paper](https://arxiv.org/abs/1806.03377?utm_source=chatgpt.com)

Supports 1F1B scheduling, weight stashing, and pipeline execution semantics.

**5. Adam convergence**

Reddi, Kale, and Kumar, *On the Convergence of Adam and Beyond* (ICLR 2018).

[Read the original paper](https://openreview.net/forum?id=ryQu7f-RZ\&utm_source=chatgpt.com)

Important for discussing the limitations of Adam's convergence behavior.

**One additional recommendation:** The Mist and PGCS sections should cite the original publications directly whenever they describe a system's architecture, optimization strategy, assumptions, or experimental results. Those claims should not rely solely on general distributed-training literature.

## **9. Final revision checklist for the author**

I would have your roommate work through these revisions in the following order.

## **Pre-submission technical revision checklist**

Prioritized actions for the paper's final revision.

**Priority 1 — Mathematical correctness**

- Verify SGD, momentum, Adam, and AdamW equations.
- Distinguish coupled L2 regularization from decoupled weight decay.
- Explain weighted versus unweighted gradient aggregation.
- Verify pipeline utilization and bubble equations.
- Explain weight staleness and parameter-version consistency.
- Qualify all convergence guarantees with their assumptions.

**Priority 2 — Conceptual precision**

- Define hardware, network, statistical, and workload heterogeneity separately.
- Explain which heterogeneity dimensions Mist and PGCS address.
- Distinguish synchronous from asynchronous optimization.
- Separate convergence guarantees from empirical performance.
- Explain communication-computation overlap.

**Priority 3 — Experimental rigor**

- Distinguish strong scaling from weak scaling.
- Define throughput and efficiency metrics.
- Verify benchmark configurations and baselines.
- Qualify performance improvements by experimental conditions.
- Include limitations and trade-offs for each approach.

**Priority 4 — Academic presentation**

- Cite original sources for mathematical formulations.
- Verify every quantitative claim against its source.
- Remove unsupported universal statements.
- Ensure terminology is consistent throughout.
- Check equations, notation, and bibliography formatting.

Share this reply

## **My final recommendation**

I would not expand the paper substantially. Instead, I would focus on making its existing arguments more rigorous.

The five changes that would have the greatest impact are:

1. **Fix optimizer mathematics:** Make the distinction between Adam, AdamW, and distributed gradient aggregation explicit.
2. **Clarify pipeline scheduling:** Explain GPipe versus 1F1B, pipeline bubbles, stage imbalance, and weight staleness.
3. **Qualify convergence:** Stop short of claiming convergence guarantees without specifying assumptions and algorithm-specific results.
4. **Separate heterogeneity dimensions:** Treat hardware, network, statistical, and workload heterogeneity as different technical challenges.
5. **Strengthen comparisons:** Make sure performance claims are supported by comparable experimental configurations.

The overarching principle should be:

**Every mathematical claim should have explicit assumptions, every performance claim should have experimental context, and every theoretical guarantee should identify its scope.**

That is what will move the paper from a technically knowledgeable overview to a more rigorous graduate-level research paper.