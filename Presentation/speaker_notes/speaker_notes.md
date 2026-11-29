# CSCI 652 - Distributed LLM Training

## Slide 1 - Distributed LLM Training

1 minute | 0:00 - 1:00

* Introduce distributed LLM training from a distributed systems perspective.
* Large models exceed the computational and memory capabilities of individual GPUs.
* Adding more GPUs introduces communication and coordination overhead.
* LLaMA-3 training:
  + Approximately 16, 000 NVIDIA H100 GPUs.
  + Only 38 - 41% model FLOPs utilization (MFU).
  + MFU measures useful model computation relative to theoretical peak computational capacity.
* Three fundamental challenges:
  + Scalability: Effectively utilize additional resources.
  + Efficiency: Maximize useful computation.
  + Reliability: Maintain training progress despite failures.
* Research question: How do we efficiently coordinate distributed training while minimizing communication and synchronization overhead?

Transition: First, we need to understand how a single training iteration works.

## Slide 2 - One Training Iteration

1 minute | 1:00 - 2:00

* Four fundamental training operations:
  + Forward propagation: Generate predictions.
  + Loss computation: Measure prediction error.
  + Backpropagation: Calculate gradients.
  + Optimizer update: Adjust model parameters.
* Gradients indicate how parameter changes affect the loss.
* Explain the simplified gradient descent equation:

\\[ \theta\_{t+1}=\theta_t-\eta g_t \\]

* Theta: model parameters.
* Eta: learning rate.
* G: calculated gradient.
* In distributed training, multiple workers independently calculate gradients.
* These gradients must be coordinated before synchronous updates.

Transition: How do we combine independently calculated gradients?

## Slide 3 - Distributed Workers Need a Shared Update

1.5 minutes | 2:00 - 3:30

* Each worker maintains an equivalent model replica.
* Training data is divided among workers.
* Workers independently perform forward and backward propagation.
* Different training samples produce different local gradients.
* Independent updates would cause model replicas to diverge.
* Aggregate local gradients into a global gradient:

\\[ g=\frac{g_1+g_2+g_3}{3} \\]

* Simple averaging assumes equal-sized local batches.
* Unequal batches require weighted averaging.
* All workers apply the same global gradient using consistent optimizer states.
* Distributed systems concepts:
  + Local computation.
  + Message passing.
  + Result aggregation.
  + Replicated state consistency.

Key takeaway: Distribute computation while coordinating model updates.

## Slide 4 - Three Dimensions of Parallelism

1.5 minutes | 3:30 - 5:00

Data parallelism (DP)

* Distribute training samples.
* Each worker maintains a model replica.
* Workers independently calculate gradients.
* Synchronize gradients between replicas.
* Bottleneck: gradient communication and replicated memory.

Tensor parallelism (TP)

* Distribute mathematical operations within model layers.
* Partition large matrices between GPUs.
* Workers calculate partial results.
* Exchange and combine partial results.
* Bottleneck: frequent collective communication.

Pipeline parallelism (PP)

* Distribute different model layers.
* Each worker executes a different pipeline stage.
* Activations travel forward; activation gradients travel backward.
* Microbatches improve concurrent execution.
* Bottleneck: pipeline bubbles and scheduling dependencies.

Key takeaway: Each strategy distributes something different and introduces different communication requirements.

## Slide 5 - Distributed Task Distribution

1.5 minutes | 5:00 - 6:30

Distribution

Four stages of distributed task execution:

1. Task decomposition.
2. Task assignment.
3. Local computation.
4. Result aggregation.

Walk through the four-worker diagram.

* Eight training samples distributed across four workers.
* Each worker receives two samples.
* Workers independently compute local gradients.
* Collective communication aggregates results.
* Every replica performs a coordinated update.

Load balancing:

* Equal workloads do not guarantee equal execution times.
* Workers may have different computational capabilities.
* Slow workers can delay overall progress.
* Assign smaller workloads to slower workers when appropriate.
* Unequal workloads require correctly weighted gradient aggregation.

Key takeaway: Effective task distribution requires both workload balancing and correct result aggregation.

## Slide 6 - Hybrid Parallelism Must Match Topology

1.5 minutes | 6:30 - 8:00

* Modern frameworks combine DP, TP and PP.
* Known as hybrid or 3D parallelism.

Explain the eight-GPU example.

\\[ 8=2\_{\text{DP}}\times2\_{\text{TP}}\times2\_{\text{PP}} \\]

* Two model replicas.
* Two pipeline stages per replica.
* Two tensor-parallel GPUs per stage.
* Different worker groups perform different communication operations.

Network topology:

* Intra-node: communication within a server.
  + NVLink, NVSwitch, PCIe.
* Inter-node: communication between servers.
  + InfiniBand, RoCE.
* Tensor parallelism benefits from fast local interconnects because communication is frequent.
* Data parallelism synchronizes matching gradient shards across replicas.
* Poor worker placement increases communication overhead.
* Megatron-LM combines these parallelism strategies.

Key takeaway: Logical worker organization should match physical network topology.

## Slide 7 - Parameter Server vs. Ring AllReduce

1.5 minutes | 8:00 - 9:30

Parameter server

Centralized aggregation

Ring AllReduce

Distributed aggregation

Parameter server:

* Centralized communication architecture.
* Workers push local gradients to servers.
* Servers aggregate gradients and update parameters.
* Workers pull updated parameters.
* Advantages: straightforward coordination.
* Disadvantages: server bandwidth, congestion and scalability bottlenecks.
* Sharding servers can distribute some of the load.

Ring AllReduce:

* Decentralized collective communication.
* Workers communicate with neighboring workers.
* No dedicated central aggregation server.
* Two phases: ReduceScatter and AllGather.
* Distributes communication workload across workers.
* Still sensitive to slow links and communication latency.

Key takeaway: Ring AllReduce removes the centralized aggregation bottleneck, not communication overhead itself.

## Slide 8 - Collective Communication Primitives

1.5 minutes | 9:30 - 11:00

Collective communication

* Collective operations coordinate communication across groups of distributed workers.
* Fundamental distributed computing operations, not exclusive to machine learning.

| Operation     | Talking point                                         |
| ------------- | ----------------------------------------------------- |
| Broadcast     | One worker sends identical data to everyone.          |
| Scatter       | Partition data and distribute individual chunks.      |
| Reduce        | Aggregate contributions at one destination.           |
| AllGather     | Every worker receives all data partitions.            |
| ReduceScatter | Aggregate values and distribute reduced partitions.   |
| AllReduce     | Every worker receives the complete aggregated result. |

Blue: input data. Teal: resulting data. ReduceScatter uses two workers for simplicity.

* Broadcast: initialize model replicas.
* Scatter: distribute tasks.
* Reduce: centralized gradient aggregation.
* AllGather: reconstruct sharded parameters.
* ReduceScatter: distribute aggregated gradient shards.
* AllReduce: synchronize gradients across replicas.

Remember: Ring AllReduce = ReduceScatter + AllGather.

## Slide 9 - Ring AllReduce: Step-by-Step

3 minutes | 11:00 - 14:00

AllReduce

* Four workers arranged in a logical ring.
* Each worker communicates with its neighbor.
* Gradient vectors are partitioned into chunks.
* Each phase requires three communication rounds.

### Initial gradients

0/6

Each worker starts with its own gradient vector.

Start

Reduced

Complete

Previous

ResetNext

Phase 1 - ReduceScatter:

* Workers exchange and aggregate gradient chunks.
* Follow the first gradient element:
  + Round 1: 1 + 5 = 6.
  + Round 2: 6 + 9 = 15.
  + Round 3: 15 + 13 = 28.
* Other chunks are aggregated simultaneously.
* After three rounds, each worker owns one fully reduced chunk.

Phase 2 - AllGather:

* Workers exchange completed gradient chunks.
* No additional summation.
* Three rounds distribute all completed chunks.
* Every worker obtains the same summed gradient:
  + [28, 32, 36, 40].
* Divide by four to obtain the average:
  + [7, 8, 9, 10].

Communication complexity:

* N workers.
* N−1 rounds per phase.
* Total: 2(N−1) rounds.

Key takeaway: ReduceScatter performs aggregation; AllGather performs distribution.

## Slide 10 - Communication Cost and Scaling Bottlenecks

2 minutes | 14:00 - 16:00

* Adding GPUs reduces computation per worker.
* Communication costs do not decrease proportionally.
* Ring AllReduce communication cost:

\\[ T\_{\text{ring}}\approx \underbrace{2(N-1)\alpha}\_{\text{Latency}}+ \underbrace{\frac{2(N-1)S}{NB}}\_{\text{Data transfer}} \\]

* N: number of workers.
* Alpha: startup latency per round.
* S: gradient size.
* B: effective network bandwidth.
* More workers mean more communication rounds.

Point to the scaling graph.

#### Illustrative computation vs. communication time

Computation

Communication

Analytical example, not experimentally measured results.

* Assumptions: 800 ms initial computation, 2 GB gradients, 100 Gbps bandwidth.
* Two workers: 400 ms compute, 160 ms communication.
* Eight workers: 100 ms compute, 281 ms communication.
* Thirty-two workers: 25 ms compute, 313 ms communication.
* Communication eventually dominates execution time.

Performance metrics:

* Speedup = original time / parallel time.
* Scaling efficiency = speedup / worker count.
* Strong scaling: fixed workload, increasing workers.

Key takeaway: More GPUs do not guarantee proportional speedup.

## Slide 11 - Synchronization and Stragglers

2 minutes | 16:00 - 18:00

Synchronization

* Distributed workers must coordinate dependent operations.
* Synchronous updates require the necessary gradient contributions.

Straggler problem:

* Fast workers finish before slow workers.
* Faster workers wait at synchronization points.
* Causes:
  + Hardware heterogeneity.
  + Network congestion.
  + Uneven workloads.
  + Hardware degradation.

Synchronous training:

* Consistent coordinated updates.
* Slow workers delay progress.
* Without overlap:

\\[ T\_{\text{step}}\approx\max_i(T\_{\text{compute}, i})+T\_{\text{sync}} \\]

Asynchronous training:

* Workers can progress independently.
* Less global waiting.
* Gradients may use outdated parameters.
* Gradient staleness can affect convergence.

Fault tolerance:

* Failed workers can cause collective operations to fail or hang.
* Recovery requires failure detection, checkpointing and consistent state restoration.

Key takeaway: Synchronization trades resource utilization against consistency and coordination requirements.

## Slide 12 - Hide Communication on the Critical Path

1 minute | 18:00 - 19:00

\- Objective: reduce exposed communication overhead.

Sequential execution:

* Compute first, communicate afterward.
* Total time = computation + communication.

Overlapped execution:

* Communicate while other computations continue.
* Ideal lower bound: maximum of computation and communication time.

Techniques:

* Non-blocking collective communication.
* Gradient bucketing: communicate gradients as they become available.
* Gradient accumulation: combine multiple microbatch gradients before synchronization.

Limitations:

* Computational dependencies.
* Hardware resource contention.
* Perfect overlap is not always achievable.

Transition: PGCS applies this overlap principle across independent expert models.

## Slide 13 - PGCS: Overlap Across Expert Models

1.5 minutes | 19:00 - 20:30

Paper: Li et al. - Parallel Gradient Computation and Synchronization [3].

Problem:

* Single data centers have limited resources.
* Geographically distributed training introduces network latency and bandwidth constraints.
* GPUs remain idle during synchronization.

Proposed solution:

* Train multiple independent expert models.
* Experts share the same architecture.
* Worker groups calculate gradients.
* Parameter servers perform synchronization.
* Synchronize Expert A while computing gradients for Expert B.
* Adjust local batch sizes according to available resources.

BLP algorithm:

* Bisection and linear programming.
* Represent interconnected data centers as a graph.
* Distribute gradient chunks across spanning trees.
* Optimize bandwidth allocation and synchronization latency.

Results:

* These are simulated results, not actual multi-year training runs.
* Physical experiments: 16 RTX 4090 GPUs, Llama-3.2-1B.
* Reported similar merged-model perplexity.

Key takeaway: Overlap independent expert workloads to reduce exposed synchronization overhead.

## Slide 14 - Mist: Co-optimize Memory and Parallelism

2 minutes | 20:30 - 22:30

Paper: Zhu et al. - Mist, EuroSys 2025 [4].

Problem:

* Distributed training involves numerous optimization choices.
* Memory, parallelism and communication decisions are interconnected.
* Independent optimization can produce inefficient configurations.

Memory optimization techniques:

* ZeRO: Distribute redundant model states.
* Activation checkpointing: Recompute activations instead of storing everything.
* CPU offloading: Transfer selected data from GPU memory to CPU memory.
* Each technique introduces computation or communication trade-offs.

Three contributions:

* Overlap-aware scheduling.
  + Coordinate computation, communication and memory transfers.
* Symbolic performance prediction.
  + Estimate runtime and memory requirements.
* Hierarchical tuning.
  + Optimize configurations within and between pipeline stages.
  + Account for microbatch imbalances.

Results:

Speedup relative to each baseline

Megatron-LM

* Average 1.28×
* Maximum 1.73×

Aceso

* Average 1.27×

* Maximum 2.04×

Evaluated GPT-3, Llama and Falcon configurations
Up to 32 NVIDIA L4 or A100 GPUs.
Speedups are relative to baselines, not scaling efficiency.

Key takeaway: Optimize memory, computation and communication together.

## Slide 15 - Critical Analysis and Open Problems

1.5 minutes | 22:30 - 24:00

PGCS limitations:

* Spanning-tree search complexity as network size increases.
* Changing network bandwidth.
* Dependence on independently trainable expert models.
* More large-scale physical validation needed.

Mist limitations:

* Performance predictions depend on modeling assumptions.
* Evaluated at up to 32 GPUs.
* Uncertain effectiveness at substantially larger scales.
* Dynamic workloads and heterogeneous hardware introduce complexity.

Open distributed systems problems:

* Near-linear scalability.
* Adaptive synchronization.
* Topology-aware communication.
* Dynamic load balancing.
* Worker failure detection and recovery.

Proposed evaluation metrics:

* Training throughput.
* Scaling efficiency.
* GPU utilization.
* Communication overhead.
* Memory consumption.
* Tail iteration latency.
* Failure recovery time.
* Time to target loss.

Key takeaway: Faster iterations alone do not establish scalability, convergence or reliability.

## Slide 16 - Conclusion: Coordinate, Do Not Just Scale

1 minute | 24:00 - 25:00

Return to the central research question.

Partition

* Select appropriate parallelism strategies.
* Consider GPU memory and computational requirements.
* Match logical worker placement to network topology.

Coordinate

* Efficient gradient aggregation.
* Reduce synchronization waiting.
* Overlap computation and communication.
* Balance distributed workloads.

Validate

* Measure actual performance.
* Consider scalability, convergence and reliability.

Research contributions:

* PGCS: overlap synchronization across independent expert models.
* Mist: jointly optimize memory, parallelism and scheduling.

Closing statement: Efficient distributed LLM training is not simply about increasing the number of GPUs. It is about intelligently coordinating distributed resources while minimizing communication overhead and preserving correct model updates.

Thank the audience and open the Q&A.

## Slide 17 - References

During Q&A

* [1] Duan et al. - Distributed infrastructure, scalability and reliability.
* [2] Zeng et al. - Parallelism and distributed communication architectures.
* [3] Li et al. - PGCS architecture and experimental evaluation.
* [4] Zhu et al. - Mist architecture and performance evaluation.
* Three published articles and one supplementary arXiv preprint.
* Numbered citations identify research material throughout the presentation.
# Quick Presentation Cheat Sheet

## Essential formulas

| Concept                       | Formula                                          |
| ----------------------------- | ------------------------------------------------ |
| Gradient descent              | \\(\theta\_{t+1}=\theta_t-\eta g_t\\)            |
| Gradient averaging            | \\(g=\frac{1}{N}\sum\_{i=1}^{N}g_i\\)            |
| Hybrid parallelism            | \\(N=DP\times TP\times PP\\)                     |
| Ring AllReduce rounds         | \\(2(N-1)\\)                                     |
| Ring communication volume     | \\(\frac{2(N-1)S}{N}\\)                          |
| Ring communication time       | \\(2(N-1)\alpha+\frac{2(N-1)S}{NB}\\)            |
| Speedup                       | \\(T_1/T_N\\)                                    |
| Scaling efficiency            | \\(\frac{T_1}{NT_N}\times100\\%\\)               |
| Synchronization               | \\(\max_i(T_i)+T\_{\text{sync}}\\)               |
| Serial execution              | \\(T\_{\text{compute}}+T\_{\text{comm}}\\)       |
| Ideal overlapping lower bound | \\(\max(T\_{\text{compute}}, T\_{\text{comm}})\\) |

## Essential research findings

| Research                  | Figure to remember                       |
| ------------------------- | ---------------------------------------- |
| LLaMA-3                   | 16, 000 GPUs; 38 - 41% MFU                  |
| PGCS                      | 435 simulated training days              |
| PGCS vs. parameter server | 86.46% simulated training time reduction |
| PGCS vs. Ring             | 58.53% simulated training time reduction |
| PGCS vs. Tree             | 31.17% simulated training time reduction |
| Mist vs. Megatron-LM      | 1.28× average; 1.73× maximum             |
| Mist vs. Aceso            | 1.27× average; 2.04× maximum             |

## Highest-priority slides

* 5 Distributed Task Distribution 1.5 min

* 7 Parameter Server vs. Ring AllReduce 1.5 min

* 8 Collective Communication Primitives 1.5 min

* 9 Ring AllReduce: Step-by-Step 3 min

* 10 Communication Cost and Scaling 2 min

* 11 Synchronization and Stragglers 2 min
