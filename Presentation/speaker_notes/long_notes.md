
# Slide 1 — Distributed LLM Training
**Duration: 1 minute | 0:00–1:00**

Today, I will be discussing distributed training of large language models, specifically from a distributed systems perspective.

The central research question of this presentation is: How can distributed systems coordinate parallel training while minimizing communication and synchronization overhead?

As large language models increase in size, the computational and memory requirements exceed the capabilities of individual GPUs. We need to distribute model parameters, gradient computations, optimizer states and other training resources across multiple devices.

However, simply increasing the number of GPUs does not necessarily result in proportional performance improvements.

*Point to the statistics on the right.*

For example, Duan and colleagues report that LLaMA-3 training used approximately 16,000 NVIDIA H100 GPUs while achieving only 38 to 41 percent model FLOPs utilization.

Model FLOPs utilization measures how effectively the system uses its theoretical computational capacity.

This illustrates three fundamental distributed systems challenges: scalability, efficiency and reliability.

Throughout this presentation, I will focus on how distributing computation introduces communication and coordination challenges, and how existing research attempts to address them.

**Transition:** To understand these challenges, we first need to understand what happens during a training iteration.

---

# Slide 2 — One Training Iteration
**Duration: 1 minute | 1:00–2:00**

Before discussing distributed training, we need to establish how a neural network performs a single training iteration.

*Follow the diagram from left to right.*

Training consists of four primary steps.

First, during the forward pass, input data passes through the model to generate predictions.

Second, a loss function measures the difference between the predicted and expected outputs.

Third, backpropagation calculates gradients. These gradients indicate how changes to individual model parameters influence the loss.

Finally, the optimizer uses these gradients to update the model parameters.

*Point to the equation.*

This equation represents a simplified gradient descent update.

Theta represents the model parameters, eta represents the learning rate, and g represents the calculated gradient.

The objective is to adjust the parameters in a direction that reduces the loss.

In a distributed environment, different workers calculate different local gradients. These gradients must be coordinated before a synchronous optimizer update can occur.

**Transition:** This introduces our first distributed computing problem: combining independently calculated results.

---

# Slide 3 — Distributed Workers Need a Shared Update
**Duration: 1.5 minutes | 2:00–3:30**

In a conventional data-parallel distributed training system, multiple workers maintain copies of the same model.

Instead of processing the entire training batch on a single GPU, we divide the training data among multiple workers.

*Point to the three workers.*

In this example, Worker 1 processes Batch 1, Worker 2 processes Batch 2, and Worker 3 processes Batch 3.

Each worker independently performs forward propagation, computes its loss and performs backpropagation.

This produces three local gradients.

However, because the workers process different training samples, their local gradients will generally be different.

If each worker independently updated its model using only its own gradient, the model replicas could gradually diverge.

To prevent this, the system aggregates the local gradients into a shared global gradient.

*Point to the aggregation equation.*

For equal-sized local batches, the global gradient is calculated by averaging the three local gradients.

If the workers process different numbers of samples, their local mean gradients must instead be weighted according to their respective sample counts.

Once the aggregation is complete, every worker applies the same global gradient using a consistent optimizer state.

This maintains logical consistency across the model replicas.

From a distributed systems perspective, this process involves independent local computation followed by communication, aggregation and coordinated updates to replicated state.

**Transition:** Data parallelism is only one method of distributing computation. Larger models require additional partitioning strategies.

---

# Slide 4 — Three Dimensions of Parallelism
**Duration: 1.5 minutes | 3:30–5:00**

There are three primary parallelism strategies used in distributed LLM training: data parallelism, tensor parallelism and pipeline parallelism.

The key difference is what part of the workload each strategy distributes.

*Point to the data parallelism diagram.*

Data parallelism distributes the training samples.

Each worker maintains a model replica but processes a different subset of the training data.

The primary communication requirement is gradient synchronization between replicas.

This works well when the model can fit within the available memory of a replica.

*Point to the tensor parallelism diagram.*

Tensor parallelism distributes computations within individual model layers.

For example, a large matrix operation can be divided among multiple GPUs. Each GPU computes a portion of the operation, and the partial results are communicated and combined.

The main disadvantage is that communication is required frequently during forward and backward propagation.

*Point to the pipeline parallelism diagram.*

Pipeline parallelism distributes different layers of the model across different workers.

One GPU might process the first group of layers, while another processes the next group.

Intermediate activations travel forward through the pipeline, while activation gradients travel backward.

Because each stage depends on other stages, workers can experience idle periods called pipeline bubbles.

These strategies solve different resource limitations, but each creates a different distributed communication pattern.

**Transition:** Regardless of which parallelism strategy we choose, the system must determine how to assign and coordinate the distributed tasks.

---

# Slide 5 — Distributed Task Distribution
**Duration: 1.5 minutes | 5:00–6:30**

This slide focuses specifically on task distribution, which is one of the fundamental operations of a distributed computing system.

Distributed task execution can be broken into four stages: task decomposition, task assignment, local execution and result aggregation.

*Point to the four-worker example.*

Suppose we have eight training samples and four GPU workers.

The first step is task decomposition. We divide the eight samples into four separate batches.

The second step is task assignment. Each worker receives two samples.

The third step is local computation. Each worker independently performs forward propagation and backpropagation using its assigned samples.

This produces four local gradients.

Finally, the workers participate in a collective aggregation operation to calculate the global gradient.

Every model replica uses this result to perform its update.

An important distributed systems challenge is load balancing.

Suppose Worker 4 is significantly slower than the other workers. Even if all workers receive an equal number of samples, Worker 4 may take longer to finish its computation.

One possible solution is to assign smaller workloads to slower workers and larger workloads to faster workers.

However, when local batch sizes differ, we must correctly weight their gradient contributions.

This demonstrates the distinction between distributing work efficiently and combining distributed results correctly.

**Transition:** Task assignment also depends on the physical connections between workers.

---

# Slide 6 — Hybrid Parallelism Must Match Topology
**Duration: 1.5 minutes | 6:30–8:00**

Modern large-scale training frameworks often combine data, tensor and pipeline parallelism into what is known as hybrid or three-dimensional parallelism.

*Point to the eight-GPU architecture.*

In this example, we have eight GPUs.

They are organized into two data-parallel replicas, with each replica containing two pipeline stages and each pipeline stage containing two tensor-parallel GPUs.

Therefore, we have two times two times two, giving us eight GPUs.

Within each pipeline stage, tensor parallelism distributes individual model operations.

Across pipeline stages, workers exchange intermediate activations and activation gradients.

Across the two model replicas, data parallelism synchronizes corresponding gradient shards.

The important distributed systems consideration is that the logical worker organization should match the physical network topology.

GPUs within the same server may communicate using high-speed interconnects such as NVLink or NVSwitch.

Communication between servers may use technologies such as InfiniBand or RDMA over Converged Ethernet.

Because tensor parallelism requires frequent communication, it generally benefits from placement on faster local interconnects.

Data-parallel communication can operate across corresponding model shards located on different servers.

Frameworks such as Megatron-LM use combinations of these strategies.

Poor worker placement can create unnecessary communication overhead even if the computational workload itself is well distributed.

**Transition:** Once we distribute the computation, we need an efficient architecture for aggregating the resulting gradients.

---

# Slide 7 — Parameter Server vs. Ring AllReduce
**Duration: 1.5 minutes | 8:00–9:30**

Two important approaches to distributed gradient aggregation are parameter servers and Ring AllReduce.

*Point to the parameter server architecture.*

The parameter server uses a centralized aggregation architecture.

Workers independently calculate their local gradients and send them to a designated server.

The server aggregates the gradients, updates the model parameters and distributes the updated parameters back to the workers.

The advantage is relatively straightforward coordination and centralized parameter management.

The disadvantage is that many workers compete for the server's computational and network resources.

As the number of workers increases, the server's incoming and outgoing bandwidth can become a bottleneck.

Parameter servers can be sharded across multiple devices to distribute some of this workload, but aggregation capacity remains an important consideration.

*Point to the Ring AllReduce architecture.*

Ring AllReduce takes a different approach.

Instead of communicating through a central server, workers are connected in a logical ring.

Each worker communicates with neighboring workers, exchanging portions of its gradients.

The process consists of two phases: reduce-scatter and all-gather.

The advantage is that distributed workers share the communication workload rather than directing all traffic through a single aggregation server.

However, Ring AllReduce still requires coordinated communication and remains sensitive to network latency and slow links.

**Transition:** Before walking through the Ring AllReduce algorithm, I want to explain the communication primitives that make it possible.

---

# Slide 8 — Collective Communication Primitives
**Duration: 1.5 minutes | 9:30–11:00**

Collective communication refers to coordinated communication operations involving a group of distributed processes.

These operations are fundamental to distributed computing and are not exclusive to machine learning.

*Walk through the six operations on the slide.*

The first operation is Broadcast.

Broadcast takes data from one worker and distributes an identical copy to every other worker.

In distributed training, this can be used to initialize model replicas.

The second operation is Scatter.

Scatter divides data into separate partitions and distributes those partitions to different workers.

This is useful when distributing computational workloads.

The third operation is Reduce.

Reduce combines values contributed by multiple workers and returns the result to a designated destination.

For example, reducing the values one, two, three and four through summation produces ten.

The fourth operation is AllGather.

AllGather collects distinct data partitions from multiple workers and distributes the combined result to every worker.

This can be used to reconstruct sharded model parameters.

The fifth operation is ReduceScatter.

ReduceScatter aggregates corresponding elements provided by workers but distributes only one portion of the aggregated result to each worker.

Finally, AllReduce aggregates the contributions from every worker and returns the complete aggregated result to every worker.

*Point to the equation at the bottom.*

Ring AllReduce combines ReduceScatter and AllGather.

The first phase performs distributed aggregation, while the second phase distributes the completed results.

**Transition:** We can now walk through exactly how those two operations work in a four-worker ring.

---

# Slide 9 — Ring AllReduce: Step-by-Step
**Duration: 3 minutes | 11:00–14:00**

This slide demonstrates the actual communication and aggregation process of Ring AllReduce.

We have four workers arranged in a logical ring.

Worker 0 sends to Worker 1, Worker 1 sends to Worker 2, Worker 2 sends to Worker 3, and Worker 3 sends back to Worker 0.

Each worker starts with a different four-element gradient vector.

For simplicity, each element represents a gradient chunk. In a real LLM training system, these chunks would contain much larger tensors.

There are two phases, each requiring three communication rounds.

## Phase 1: Reduce-scatter

*Point to the initial values and the first communication round.*

During the first round, each worker sends one chunk to its neighboring worker.

For example, Worker 0 sends its first gradient value, which is one, to Worker 1.

Worker 1 already has a value of five for that corresponding gradient element.

It adds the received value to its local value, producing six.

At the same time, the other workers perform equivalent operations on different gradient chunks.

During the second round, workers forward partially aggregated chunks to their neighbors, where additional contributions are included.

For example, the partial sum of six is forwarded to Worker 2, which adds its local contribution of nine.

This produces fifteen.

During the third round, the process continues. Worker 3 adds its contribution of thirteen to fifteen, producing twenty-eight.

At this point, the first gradient element has been fully aggregated.

*Point to the RS3 column.*

After three reduce-scatter rounds, each worker owns one completely reduced gradient chunk.

Worker 0 owns the completed value thirty-two.

Worker 1 owns thirty-six.

Worker 2 owns forty.

Worker 3 owns twenty-eight.

However, no worker yet has the complete aggregated gradient vector.

## Phase 2: All-gather

*Point to the AG1, AG2 and AG3 columns.*

The second phase distributes these completed gradient chunks.

Instead of adding newly received values, workers simply copy the fully aggregated chunks they receive.

Each communication round distributes additional completed chunks around the ring.

After three all-gather rounds, every worker has the complete aggregated gradient vector:

Twenty-eight, thirty-two, thirty-six and forty.

If we divide these values by the number of workers, which is four, we obtain the average gradient:

Seven, eight, nine and ten.

Every worker can now use the same average gradient to update its model parameters.

The important distinction is that reduce-scatter performs aggregation, while all-gather performs distribution.

For N workers, each phase requires N minus one rounds.

Therefore, the complete Ring AllReduce operation requires two times N minus one communication rounds, with the subtraction occurring inside the parentheses.

The communication volume per worker approaches approximately twice the original gradient size as the number of workers increases.

Although this distributes network traffic efficiently, the number of communication rounds still increases with the worker count.

**Transition:** This leads directly to the question of how communication affects distributed system scalability.

---

# Slide 10 — Communication Cost and Scaling Bottlenecks
**Duration: 2 minutes | 14:00–16:00**

One of the central problems in distributed computing is that increasing the number of workers does not necessarily produce proportional performance improvements.

This slide explains that problem using an idealized Ring AllReduce communication cost model.

*Point to the equation.*

The first term represents latency overhead.

Alpha represents the startup latency associated with each communication round.

Because Ring AllReduce requires two times N minus one rounds, the total latency overhead increases as the number of workers increases.

The second term represents the time required to transfer the gradient data.

S represents the gradient size in bytes, while B represents the effective network bandwidth in bytes per second.

This demonstrates that distributed communication depends on both the number of communication rounds and the amount of data transmitted.

*Point to the chart.*

This example assumes a fixed computational workload requiring 800 milliseconds on one GPU, a gradient size of two gigabytes and a network connection of 100 gigabits per second.

We assume ideal computational scaling and no communication-computation overlap.

At two workers, the computation takes approximately 400 milliseconds, while communication takes approximately 160 milliseconds.

At eight workers, computation decreases to 100 milliseconds, but communication increases to approximately 281 milliseconds.

At thirty-two workers, computation decreases to only 25 milliseconds, while communication takes approximately 313 milliseconds.

Notice that computation continues to decrease, but communication does not decrease proportionally.

This creates diminishing performance improvements.

We can quantify this using speedup and scaling efficiency.

Speedup compares the original execution time with the distributed execution time.

Scaling efficiency divides that speedup by the number of workers.

This example represents strong scaling, meaning the total computational workload remains fixed while the number of workers increases.

The results are illustrative calculations rather than experimental measurements.

The overall conclusion is that communication can eventually become the dominant performance bottleneck.

**Transition:** Communication overhead is not the only challenge. Distributed workers must also coordinate when their results become available.

---

# Slide 11 — Synchronization and Stragglers
**Duration: 2 minutes | 16:00–18:00**

Synchronization is necessary when distributed workers depend on one another's results before proceeding.

*Point to the worker timeline.*

In this example, three distributed workers begin their local computations.

Worker 1 finishes relatively quickly.

Worker 2 takes longer.

Worker 3 is the slowest worker.

Although the faster workers have completed their computations, they cannot finish the collective operation until the required contributions from the other workers are available.

This is known as the straggler problem.

Stragglers can result from heterogeneous hardware, network congestion, uneven computational workloads or hardware degradation.

In a simplified synchronous system without communication overlap, the execution time depends on the computation time of the slowest worker plus the synchronization time.

This means the fastest workers may spend significant time waiting instead of performing useful computations.

There are two general approaches to addressing this coordination problem.

The first is synchronous training.

Workers coordinate their gradients before performing model updates.

The advantage is consistent model updates.

The disadvantage is that slow or failed workers can delay the entire training job.

The second approach is asynchronous training.

Workers can continue processing without waiting for every other worker to reach the same global synchronization point.

However, this creates a problem called gradient staleness.

A worker may compute a gradient using an outdated version of the model while other workers have already updated it.

These stale gradients can negatively affect convergence.

Another important concern is fault tolerance.

If a worker fails during a synchronous collective, the operation may hang or fail entirely.

Recovery can require detecting the failed worker, restoring consistent model and optimizer states, and reconfiguring the participating workers.

Therefore, synchronization introduces a trade-off between consistency, resource utilization and reliability.

**Transition:** Instead of completely eliminating synchronization, we can also attempt to hide its overhead behind useful computation.

---

# Slide 12 — Hide Communication on the Critical Path
**Duration: 1 minute | 18:00–19:00**

Communication-computation overlap is a scheduling technique used to reduce exposed communication overhead.

*Point to the serial execution timeline.*

In the first example, computation finishes before communication begins.

The total execution time is approximately the sum of the computation time and communication time.

*Point to the overlapping timeline.*

In the second example, communication occurs while computation is still being performed.

During backpropagation, gradients become available at different times.

Rather than waiting for all gradients to be calculated, the system can organize available gradients into buckets and initiate non-blocking collective communication.

The GPU can continue computing other gradients while communication progresses.

The ideal lower bound is determined by the larger of the computation and communication times.

However, perfect overlap is not guaranteed because of execution dependencies and competition for hardware resources.

Another approach is gradient accumulation.

Workers calculate and accumulate gradients across multiple microbatches before performing synchronization.

This can reduce synchronization frequency, although changes to the effective batch size must be considered.

The objective is not necessarily to eliminate communication but to reduce how much communication appears on the critical execution path.

**Transition:** The first research paper applies this principle to training across geographically distributed data centers.

---

# Slide 13 — PGCS: Overlap Across Expert Models
**Duration: 1.5 minutes | 19:00–20:30**

The first research paper, by Li and colleagues, proposes a distributed training architecture called Parallel Gradient Computation and Synchronization, or PGCS.

The authors address the problem of training large language models across multiple geographically distributed data centers.

These environments introduce additional communication latency, bandwidth limitations and resource heterogeneity.

Their solution involves training multiple independent expert models that share the same architecture.

*Point to the expert-model timeline.*

While workers calculate gradients for Expert A, the system prepares subsequent operations.

Once Expert A's gradients have been calculated, parameter servers synchronize those gradients while the workers calculate gradients for Expert B.

The objective is to overlap synchronization for one expert model with useful computation for another.

Each expert model still receives its own coordinated update.

The authors also introduce a synchronization algorithm called BLP, which combines bisection and linear programming.

BLP distributes gradient chunks across spanning trees and determines bandwidth allocations that minimize synchronization latency under network constraints.

*Point to the results chart.*

Their simulation reports training times of 3,213 days for the parameter server baseline, 1,049 days for Ring, 632 days for Tree and 435 days for PGCS.

These are simulated results, not actual multi-year training experiments.

The authors also conducted smaller physical experiments using sixteen RTX 4090 GPUs and Llama-3.2-1B models.

They reported similar merged-model perplexity.

The main contribution is demonstrating how independent workloads and topology-aware communication scheduling can reduce exposed synchronization overhead.

**Transition:** The second research paper addresses a related problem by jointly optimizing computation, communication and memory management.

---

# Slide 14 — Mist: Co-optimize Memory and Parallelism
**Duration: 2 minutes | 20:30–22:30**

The second research paper, Mist, was presented by Zhu and colleagues at EuroSys 2025.

Their research addresses the problem of selecting efficient distributed training configurations.

Existing frameworks provide multiple parallelism and memory optimization techniques.

The problem is that these techniques are interconnected.

For example, reducing GPU memory consumption might allow a system to use fewer pipeline stages, reducing pipeline bubbles.

However, the memory optimization itself may introduce additional communication or computation overhead.

Mist attempts to optimize these techniques jointly.

The system combines data, tensor and pipeline parallelism with techniques such as ZeRO, activation checkpointing and CPU offloading.

ZeRO reduces redundant memory usage by distributing model states among workers.

Activation checkpointing reduces memory consumption by recomputing certain intermediate results during backpropagation.

CPU offloading transfers selected data out of GPU memory into CPU memory.

Each technique trades memory consumption against additional computation or communication.

*Point to the scheduling and prediction sections.*

Mist addresses this problem through three primary mechanisms.

First, overlap-aware scheduling coordinates computation, communication and memory transfers.

Second, symbolic performance prediction estimates the execution time and memory consumption of candidate configurations.

Third, hierarchical tuning selects optimization strategies within and between pipeline stages while accounting for microbatch execution imbalances.

*Point to the performance results.*

The authors evaluated GPT-3, Llama and Falcon configurations using up to thirty-two NVIDIA L4 or A100 GPUs.

Compared with Megatron-LM, Mist achieved an average speedup of 1.28 times and a maximum speedup of 1.73 times.

Compared with Aceso, it achieved an average speedup of 1.27 times and a maximum speedup of 2.04 times.

These values represent improvements relative to the individual baselines, not scaling efficiency.

The key contribution is demonstrating that distributed resource management should be treated as a combined optimization problem rather than a series of independent decisions.

**Transition:** Although both research approaches demonstrate performance improvements, several important distributed systems challenges remain unresolved.

---

# Slide 15 — Critical Analysis and Open Problems
**Duration: 1.5 minutes | 22:30–24:00**

Both PGCS and Mist demonstrate promising improvements, but there are several limitations and opportunities for future research.

Starting with PGCS, the BLP algorithm considers combinations of spanning trees to optimize communication.

A concern is how the search process will scale as the number of data centers and available network paths increases.

Another consideration is whether the synchronization strategy can adapt efficiently when network bandwidth changes dynamically.

For Mist, the performance predictions depend on assumptions about workloads and system behavior.

The evaluation uses clusters of up to thirty-two GPUs, so additional testing would be valuable to determine how effectively these strategies operate at substantially larger scales.

Dynamic workloads and heterogeneous hardware may also introduce additional scheduling complexity.

Both approaches could benefit from additional fault-tolerance evaluation.

For example, what happens when a worker fails, a network connection becomes degraded or one worker consistently performs slower than the others?

*Point to the proposed evaluation metrics.*

I would propose evaluating these systems under controlled conditions using identical models, datasets and optimizer configurations.

The evaluation should measure throughput, scaling efficiency, GPU utilization, memory consumption, tail iteration latency, failure recovery time and time to reach a target loss.

These measurements would provide a more complete understanding of system performance than training speed alone.

A faster training iteration is useful, but it does not necessarily establish better convergence, near-linear scalability or stronger system reliability.

**Transition:** These observations lead to three general principles for designing efficient distributed training systems.

---

# Slide 16 — Conclusion: Coordinate, Do Not Just Scale
**Duration: 1 minute | 24:00–25:00**

To conclude, distributed LLM training is fundamentally a problem of efficiently coordinating computational resources.

There are three primary principles that emerge from this research.

*Point to each section as you explain it.*

First, partition the workload appropriately.

Data, tensor and pipeline parallelism should be selected based on computational requirements, GPU memory constraints and physical network topology.

Second, coordinate the distributed workers efficiently.

Collective communication, synchronization strategies and communication-computation overlap can reduce unnecessary waiting and exposed communication overhead.

Third, validate system performance comprehensively.

Throughput alone is insufficient. Distributed systems must also be evaluated in terms of scalability, model quality, resource utilization and reliability.

PGCS demonstrates how independent expert workloads can be used to overlap synchronization and computation.

Mist demonstrates the importance of jointly optimizing memory management, parallelism and communication scheduling.

Together, these approaches illustrate that the objective of distributed LLM training is not simply to increase the number of GPUs.

The objective is to intelligently coordinate those GPUs while maintaining efficient communication, reliable execution and correct model updates.

Thank you. I am happy to take any questions.

---

# Slide 17 — References
**Duration: Q&A**

These are the four primary research sources used throughout the presentation.

The two survey papers establish the distributed training infrastructure, parallelism strategies and communication fundamentals.

The PGCS and Mist papers provide specific research contributions and performance evaluations.

The numbered citations throughout the presentation correspond to these references.

*Leave this slide visible during the question-and-answer session.*