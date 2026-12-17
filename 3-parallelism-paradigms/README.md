# on distributed training & inference paradigms

## overview

deep learning models have gotten progressively larger over the last decade. with the proliferation of large language models, making efficient use of hardware is more important than ever for optimizing cost, and in many cases, even getting things to run. for large models, you can't simply download the weights and start inference / training on your gpu without worrying about their memory footprint. a couple of days ago, thinking machines released their latest multi-modal model `Inkling-2-Small` - the _small_ in the title had me excited for a moment. all the excitement came crashing down when i saw the parameter count - 594B (!!!). at half precision (bf16), this model would be 1.2 TB. a single h100 gpu has "only" 80 GB HBM - you'd need at least 15 of these just to hold the weights. the practical way to start using the modern frontier-scale models is through distributed multi-gpu setups, which will be the focus of our discussion.

this article takes a theoretical and technical approach - we'll define the formal framework for gpu communication, look at various paradigms for distributing a model across gpu nodes and clusters, and examine what kind of distributed setup works best under different conditions and requirements. 

## gpu communication

a distributed setup, where the model weights and intermediate results are scattered across devices, will require them to communicate and coordinate. how the data moves and its throughput depends on the connections between those devices: are they connected via high bandwidth nv-links, or do they communicate over a network? similarly, the connection topology also impacts the throughput by dictating which paths exist and how contended they are: are the gpus linked through the host cpu, directly point-to-point, or through an nv-switch that gives full-bandwidth any-to-any connectivity?

understanding the hardware connections in depth, however, is a topic for another day, and frankly not my area of expertise (yet). in this section, we're going to discuss the api-level functions exposed by libraries like nccl for inter-device communication. these primitives are agnostic to the underlying hardware topology and are universally available. however, the knowledge of the hardware topology remains crucial to make decisions on choosing the parallelism strategy, and to understand the bottlenecks that can hurt our system's performance.

### communication primitives

a communication primitive is a basic operation for moving data between devices, with precisely defined semantics: who holds what before, and who holds what after. they come in two kinds: point-to-point operations between a pair of gpus, and collectives, where a whole group of gpus participates together. every parallelism strategy we’ll look at is built out of these, so it’s worth getting comfortable with them before moving on.

#### send / recv

send / recv is the simplest primitive: one gpu copies a tensor into the memory of another. the sender keeps its data, the receiver ends up with an identical copy, and nobody else is involved. both sides must agree on the shape and dtype, and every send needs a matching recv. as we'll see later, this is the building block for pipeline parallelism, where activations are handed from one stage to the next.

#### all-reduce

all-reduce is a collective primitive with every device in a group participating in the transaction. at the start, each participating device holds its own value of the tensor, of the same shape and data type as the others. all-reduce allows all the devices to sync the tensor by applying a reducing function, like sum, product, min, and max to the values. after the operation, every device holds the same tensor, the element-wise reduction across all devices’ inputs. the efficient implementations of this primitive (ring / tree) deserve their own discussion, but is out of scope for the current one. all-reduce is used to sync gradients across gpus in data parallelism (we'll cover this later).

#### all-gather

all-gather is another collective, but where all-reduce combines values, all-gather assembles them. at the start, each participating device holds a part of the full tensor. a concatenation of the tensors from each device (in rank order), along an axis, gives us the entire tensor. typically, the parts are disjoint shards that together make up the full tensor. after the operation, every device holds the same concatenated tensor. for e.g., say we have 4 devices in the group containing `d, a, b` shaped slice each. then after the all-gather operation along axis-0, each device holds the full `4d, a, b` tensor.  

#### broadcast

broadcast is a one-to-many collective: one designated device, the root, sends its tensor to every other device in the group. before the operation only the root holds the data, and afterwards every device holds an identical copy. semantically, it is equivalent to individual send/recv operations between the source device and every target device, but nccl exposes this as a separate primitive to allow for more optimized data transfer (in a ring). it’s typically used to get all devices to the same starting state, for example when the weights loaded on one device need to be distributed to every other device in the group.

#### reduce-scatter

reduce-scatter starts like all-reduce: each device holds its own tensor of the same shape, and the tensors are aggregated element-wise with a reduction function. the difference is where the result ends up. instead of every device receiving the full reduced tensor, each device receives only one shard of it (the i-th chunk goes to device i), which is the same state all-gather starts from. the result is equivalent to an all-reduce where each device then discards everything except its shard, but it’s cheaper, since the full result is never materialized on every device. it’s used in sharded data-parallel schemes like zero and fsdp: each device computes gradients on its own mini-batch, and a reduce-scatter sums them while leaving each device with only the gradients for the parameters it owns (more on that later).

an all-reduce is equivalent to a reduce-scatter followed by an all-gather: the reduce-scatter leaves each device with one fully reduced shard, and the all-gather then shares those shards so every device has the complete result. this is also how efficient implementations like ring all-reduce work in practice.

#### all-to-all

all-to-all is a collective in which every device sends a different shard of its tensor to every other device. each device splits its tensor into one chunk per device, sends chunk j to device j, and ends up holding the chunks addressed to it from everyone else (in order of source device rank). if you imagine the chunks as a grid of source device by destination device, all-to-all transposes it. unlike all-gather, the devices end with different data, and unlike reduce-scatter, nothing is reduced: it’s pure routing. it’s the primitive behind expert parallelism, where tokens are dispatched to the devices holding their assigned experts and then returned (to be covered later).

## data parallelism

data parallelism is used when the model being trained is small enough to fit inside a single gpu. in that case, having an identical copy of the model on multiple gpus (n), and splitting the mini-batch into n parts allows us to both train the model faster (because the overall task is now divided among n devices), and also unlock higher batch sizes (if the maximum possible batch size for a single gpu's memory is b, splitting the mini-batch allows an overall batch size of n\*b), thus improving the throughput.

only once at the beginning of a training run, the model is copied to all devices using the broadcast operation. while training on a mini-batch, the data is split into n equal shards and each device completes its own forward and backward pass. after the backward pass on each device is complete, the gradients are synced using the all-reduce primitive and the local copies of the model and the optimizer states held by each device are updated in parallel. this ensures consistency across devices. after this synchronization, the distributed system is ready for the next mini-batch.

a common optimization of data parallelism is that during the backward pass, the gradient synchronization starts as soon as the gradients are available for a layer or a group of layers. say, the backward pass is finished for the final layer on each device and the gradients are available. there's no need for the system to wait for the rest of the backward pass to finish; the synchronization can start immediately. therefore, in data parallelism, apart from the initial model broadcast, the communication hides behind computation for the most part.

observe carefully that merely being able to fit the model weights on each device is not sufficient: each device must also be able to hold its copies of the gradient, the optimizer states, and a master copy (full-precision) of the model if using mixed-precision training. there are ways to sidestep some of these requirements by trading-in lower memory usage at the cost of more communications across devices by using techniques like fsdp or deepspeed-zero - both of which we will cover later.

pytorch allows two ways to use data parallelism: dp (`nn.DataParallel`) and ddp (`nn.DistributedDateParallel`). pytorch's own documentation rightfully suggests using the latter but it's still worth looking at the differences. in data parallel, one gpu (rank 0) acts as the coordinator and does the extra computation (splitting data, computing loss, averaging gradients, and updating the model). the updated model is broadcast at the start of each forward pass, and the other devices stay idle while device 0 does the extra work. distributed data parallel is a truly distributed system where all devices share the workload and data transfers are not funneled through a single device. there's almost no reason to use data parallel over distributed data parallel.

since data parallelism needs only one gradient all-reduce per step, and most of it overlaps with the backward pass, it tolerates relatively low-bandwidth links well, such as the network between nodes (infiniband or ethernet). this is why data parallelism is usually the strategy that spans nodes, while communication-heavy strategies like tensor parallelism are kept inside a node on nvlink.

for inference, data parallelism is simple: there's no need for gradient synchronization, we can just host multiple instances of the model and run them independently or behind a load-balancer. it's often just called replication, though some serving frameworks do use the term data parallelism.

## model parallelism

when the memory required to train a model (which includes weights, gradients, and optimizer states) surpasses that of a single device, we can leverage multiple devices and combine them to make the training run feasible. in model parallelism, the model is split horizontally, and the model's layers are arranged sequentially along a series of devices. for instance, for a 12-layer model in a system with 4 gpus, the layers 0-1-2 could sit on gpu-0, the layers 3-4-5 could sit on gpu-1, and all the way up to the layers 9-10-11 which could sit on the final gpu-3. this is of course a simple example: the layers don't have to be equally split - although we would want each gpu device to get a similar amount of workload for maximum usage. in addition to the model weights, each device will also only hold the gradients and optimizer states for the corresponding layers. this cuts the memory requirement per device by a factor of number of devices (n).

during the forward pass, device-0 gets the complete mini-batch. it passes the data through its layers, and forwards the output of the final layer held by it onto the next device for the rest of the forward computation. each device will hold on to at least some of the intermediate activations (depending upon the amount of activation checkpointing used) for the gradient computation during the backward pass. the final device containing the final layers of the model will compute the loss and initiate the back-propagation. the backward pass traverses the devices in reverse order, computing the gradients as it goes and then updating the corresponding optimizer states and model weights. the intermediate activations stored on a device can be flushed as soon as the backward pass crosses it. once the pass reaches the first device, and its update completes, the system is ready for the next mini-batch.

in terms of communication, there are only 2\*(n-1) send/recv operations per step. communication in model parallelism is light: only the activations at each stage boundary move forward, and the matching gradients move backward, so the volume per step is small compared to the full gradient all-reduce of data parallelism. this makes it tolerant of slower links, and it is commonly used across nodes over infiniband or ethernet. the catch is latency: the stages run strictly one after another, so each device waits on the previous one, and any transfer delay lands directly on the critical path with nothing to overlap it. data parallelism can hide its all-reduce behind the backward pass, but naive model parallelism has no such cushion. efficiency is one of the biggest drawbacks of model parallelism - at any time, only a single gpu is actively involved in computation while the others sit idle, thus capping its utilization at 1/n. this idle time is known as a pipeline bubble. a related parallelism technique called pipeline parallelism addresses this concern which we will cover soon.

## pipeline parallelism

pipeline parallelism builds upon model parallelism and aims to reduce the pipeline bubbles caused by gpus sitting idle. it does so by splitting a mini-batch into m micro-batches, thereby increasing throughput and device efficiency. we start with a mini-batch made up of m micro-batches (each of which could be as large as the largest batch a single gpu allows - which increases the effective batch size by a factor of m); we'll call the micro-batches b_0, b_1, ..., b_(m-1). similar to model parallelism, b_0 starts on device 0; however, as b_0 moves forward to device 1, instead of keeping device 0 idle, we start processing the next micro-batch on device 0. b_1 trails b_0 and leads other micro-batches through the stages. this ensures that between the initial ramp-up and the final cool-down, all devices are kept busy.

after the first micro-batch finishes through all the stages in the forward direction, it is ready for the backward pass. however, the previous devices are still busy with the forward passes of the trailing micro-batches. we have the option of either waiting for all the forward passes to finish and then commencing the backward passes, or commencing the backward pass as soon as the forward pass finishes for a micro-batch, and handling the scheduling of the competing forward and backward passes with a pre-defined policy. the 2 strategies come from 2 commonly used scheduling protocols: `gpipe` and `1f1b` (introduced in pipe-dream).

in the `gpipe` scheduling policy (introduced by google), the system waits for all the forward passes to complete before triggering the backward pass in the reverse order of micro-batches. the intermediate activations for each micro-batch are held by each device for its layers, and are freed when the backward pass for the corresponding micro-batch passes over. after all the micro-batches have been through a device, the accumulated gradients can now be used for the step update. after the update, the held gradients are zeroed as the device readies itself for the next batch. at its peak, each device holds activations for all m micro-batches in the step, which can make the gpipe scheduling memory constrained at larger number of micro-batches.

by contrast, the `1f1b` scheduling policy doesn't wait for all m micro-batches to finish their forward passes, and begins the backward pass as soon as the forward pass for a micro-batch reaches the last stage. this means that at each stage, a device will have 2 jobs: one forward and one backward pass; the 1f1b policy schedules them alternately. this interweaving of forward and backward passes means that each device only has to hold a maximum of n sets of activations (instead of m, which depends on the number of micro-batches and can blow up). in doing so, this strategy relieves a critical memory constraint of the gpipe strategy, at the same efficiency.

### efficiency computations

#### g-pipe scheduling

```python
# number of devices = n
# number of mini-batches = m

# the data flow and usage for forward and backward passes is identical
# so it suffices to compute efficiency for forward pass only

# i-th batch starts at t = i
# i-th batch ends at t = i + n (because there are n stages)
# final batch, m-1, ends at t = m + n - 1 (this is the total time taken)

# busy time for each device = m
# ==> free time for each device = m + n - 1 - m = n - 1

# bubble ratio = free time for a device / total time for process = (n - 1) / (m + n - 1)
```

#### 1f1b scheduling

```python
# number of devices = n
# number of mini-batches = m

# the first batch reaches the final stage at t = n - 1
# after that, there are n sequential forward and backward passes at final device
# ==> the final device is done with its work at t = (n - 1) + (3 * m) (1 for forward and 2 for backward pass)
# after this, the batch goes through n-1 steps of backward passes (and is the final batch)
# ==> job completes at t = (n - 1) + (3 * m) + (2 * (n - 1)) = 3 * (m + n - 1)

# busy time for each device = 3 * m
# ==> free time for each device = 3 * (n - 1)

# bubble ratio = free time for a device / total time for process = (n - 1) / (m + n - 1)
```

## tensor parallelism

where model parallelism splits the model horizontally, tensor parallelism takes the orthogonal route and splits the model vertically: the weights of each layer are sharded and distributed. for example, a weight matrix with $n\*k$ rows or columns can be partitioned along either axis into $n$ shards, which can be stored on the $n$ devices on hand. each device holds a part of weights from every layer. when a mini-batch arrives, all the devices get engaged simultaneously in computing their part of the activations. the backward pass works the same way: each device contributes to the computation of a part of the resultant tensor. because all devices engage at the same time, tensor parallelism alleviates the bubble problem from pipeline parallelism. this is of course, an over-generalized introduction; we'll cover the details over due course.

### distributed matrix multiplication 

distributed matrix multiplication is the building block of tensor parallelism: with the weights distributed across devices, we need an algorithm for efficient multiplication of an input tensor with the entire weights of a layer. we can either split the weight matrices by rows or by columns. let's walk through both cases with a simple illustrating example of a 2-way split across 2 participating devices.

#### column parallel

take the case of an input matrix `x`, of shape `batch_size, d1`. the full projection matrix is of shape `d1, 2*d2` (since we want to split it along the columns, it is convenient to denote the shape as a factor of device count). the matrix is going to be split across 2 devices, with each getting a shard `w_i` of shape `d1, d2`. the input matrix `x` is copied to both devices in parallel and each device computes a part of the final matrix of shape `batch_size, d2`. the final matrix is then obtained by running the all-gather primitive along the split dimension to get the final matrix of shape `batch_size, 2*d2`.

#### row parallel

the script is flipped for row parallel: while we split the weights in the output dimension for column parallel, we'll split the weights in the input dimension here. the input matrix `x`, will have the shape `batch_size, 2*d1` and the projection matrix will have the shape `2*d1, d2`. splitting the weights along the rows will leave each device with a shard of shape `d1, d2`. in this case, the input tensor `x` will also be split, and each device will get a part of the input tensor of shape `batch_size, d1`. each device running its matrix multiplication will provide an output of shape `batch_size, d2`: a tensor of the correct output shape, but each element is only a partial-sum, missing the element-wise sums from other devices. to get the final resultant tensor, we run the all-reduce primitive and sum the elements of output from each device.

### tensor parallelism in ffn layer

both row and column parallel techniques split the computation evenly across devices, but they differ in communication: column parallel needs an all-gather, and row parallel needs an all-reduce (which moves twice the data). however, they come together elegantly in the feed-forward network layer of transformers. recall that the feed-forward layer is composed of 2 sequential dense layers: an up-projection followed by a down-projection. note that the output from column parallel is split along the output dimension, which is precisely the format required at the input of row parallel. the activation function between the two layers is element-wise, so each device can apply it to its own shard without any communication. having the up-projection served by a column parallel layer followed by a row parallel down-projection removes the need for the all-gather in the middle, leaving a single all-reduce per feed-forward layer instead of two collectives.

### tensor parallelism in attention layer

we can use similar principles with the goal of minimizing communication to design the workflow for the attention layer. let's break down the steps:

1. the input tensor `X` of shape `batch_size, seq_len, d` is projected to get `K, Q, V` tensors. the projection matrices `W_Q, W_Q, W_V` are of the shape `d, num_heads * d_head` each.
2. the `K, Q, V` tensors are reshaped to get individual tensors for each head; shape = `batch_size, seq_len, num_heads, d_head`
3. the scaled dot product attention function is applied together to the whole tensor, but mathematically, independently on each head: `X' = softmax(Q K^T / \sqrt{d_head}) V`: which gives the tensor `X'` of shape `batch_size, seq_len, num_heads, d_head`.
4. this resultant tensor is reshaped and projected to the model dimension again with a projection matrix `W_O` of shape `num_heads * d_head, d`
5. this gets us the output tensor `Y` of shape `batch_size, seq_len, d` again.

the fact that the computations for each head are independent signals towards column parallel which splits the output and keeps the input intact. we split the `W_K, W_Q, W_V` projection matrices across columns, which means the weights for some heads reside on one device and other heads on another device and so on (this means the number of heads should be divisible by the number of devices). from there on, the entire attention function can be applied independently, and each device will have a part of the intermediate tensor `X'` of shape `batch_size, seq_len, num_heads_per_device, d_head`. this neatly ties into the row parallel paradigm where the output projection matrix `W_O` is split along rows to accept a split input and outputs a full-size partial sum matrix which is collected using the all-reduce primitive. thus, we can compute the entire attention function, including projections, attention scores, soft-max, and final projections with a single all-reduce communication at the end.

a decoder-only transformer layer thus needs two all-reduces in the forward pass, one after attention and one after the ffn. note that not all operations can be neatly divided. for some operations like layer norms, the activations and weights are replicated across devices, with duplicated memory and compute. these operations are smaller in comparison to the larger distributed operations, though their replicated activations still add up in memory.

### closing remarks on tensor parallelism

i like to view tensor parallelism as stitching together the devices and then just viewing them as a single unit, with increased memory, albeit at some added communication cost. for writing high level functions, this interpretation generally suffices. in terms of communication, tensor parallelism has at least 2 collectives per transformer layer in the forward pass (and 2 more in the backward pass), compared to pipeline parallelism’s point-to-point transfers at stage boundaries. tensor parallelism’s data transfers also sit on the critical path and are much harder to hide behind computation, which means they’re a real cost in time. this makes tensor parallelism particularly sensitive to channel bandwidth, and it is usually only suitable on high-bandwidth nv-link, which in practice limits it to the gpus within a single node (typically 8).

## parallelism on massive scale: 3d parallelism

depending on the hardware configuration and layout, and particularly for smaller models (< 10B parameters), any single parallelism paradigm can be adopted independently. however, large frontier-scale models are trained on massive compute clusters, where some nodes may be connected through high-throughput interconnects, while others are separated by slower links across racks or pods. training at such scale requires combining multiple parallelism strategies, along with careful systems engineering.

as a motivating example, let's consider a 500B dense model, which is roughly comparable in scale to smaller frontier models. mixed-precision training with the adam optimizer would require approximately `500 * 18 = 9000 GB = 9 TB` of memory (about 18 bytes per parameter: bf16 weights, plus fp32 master weights, gradients and adam moments; some setups need closer to 16). a single node with 8 h100 gpus provides only `80 * 8 = 640 GB = 0.64 TB` of HBM, which is clearly insufficient. this doesn't even account for activations, which scale with sequence length and can themselves consume substantial memory, particularly for long sequences.

we cannot even fit the model entirely within a single node using tensor parallelism: we would need about 14 such nodes just for the model state. and if we do that, extending tensor parallelism across nodes would introduce prohibitively high communication overhead. but how about relying solely on pipeline parallelism? for very large models, even a single transformer layer can exceed the memory of an individual device (a 500B model with 50 layers has about 10B parameters per layer, or roughly 180 GB of training state), necessitating additional partitioning within layers alongside pipeline parallelism. relying solely on pipeline parallelism would also leave the high-bandwidth intra-node interconnects underutilized, and would need many stages and many micro-batches to keep the pipeline bubble small.

this leads us to a natural strategy: apply tensor parallelism to split individual layers across devices within a node. multiple such groups of devices can then be connected using pipeline parallelism, with each group hosting a different set of layers. recall that communication within a node is facilitated through nv-link interconnects, which offer significantly higher bandwidth, whereas inter-node communication typically relies on infiniband or ethernet, depending on the underlying infrastructure, and is comparatively slower. finally, this entire setup can be replicated across multiple groups to scale throughput and the global batch size through data parallelism, with replicas communicating gradients across the data-parallel dimension (in practice, often combined with sharding techniques like zero/fsdp rather than plain replication). this three-dimensional parallelism strategy is commonly referred to as 3D parallelism.

in summary, the rule is to put the most communication-hungry strategy on the fastest links:
- tensor parallelism (tp): splits individual layers across gpus within a node (nvlink).
- pipeline parallelism (pp): splits the model's layers across groups of gpus/nodes (point-to-point, tolerates slower links).
- data parallelism (dp): replicates (or shards) the model across multiple such groups, and syncs gradients once per step.

the total number of gpus is tp × pp × dp. for example, tp=8, pp=16 and dp=4 gives 512 gpus. note that 3d is the classic baseline: frontier models often add further dimensions such as expert parallelism and sequence/context parallelism, which we will cover later.

## case study: tensor parallelism by the numbers

so far, we've discussed computation vs communication (data transfer) time, and fast vs slow connections, without really putting any numbers on them. while our discussion so far has been qualitative in this regard, it's worth taking a segue to look at how the time is divided between computation and communication, and how connection bandwidth might impact overall performance. we'll cover the case of a simplified ffn layer forward pass using tensor parallelism over 2 devices; the same analysis can be extended to other scenarios.

### setup

- hardware: 2x h100s (sxm)
- computation task: 2 matrix multiplications; an up-projection followed by a down-projection (ffn layer)
- dimensions: model_dim = 2048; hidden_dim = 8192
- data type: bfloat16
- batch_size: 8
- sequence_length: 16384 (16k tokens)
- gpu interconnects compared: nvlink, pcie, ethernet

the total time is split between three parts: data movement within each device, communication across devices, and computation. the data movement time depends on how much data we want to move, and happens at 2 stages: the initial data movement from hbm (high bandwidth memory) to streaming multiprocessors (sms) for computation, and later when the partial results are reduced across devices via an all-reduce primitive. the computation time will be utilized in doing the actual mat-mul operations on the devices in parallel. we'll simply add the three up, which is an upper bound: in practice, loading data from hbm partly overlaps with computation inside a kernel.

we'll use the benchmarks from the [official h100 specsheet](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306).

### memory operation: per device data movement

this stage doesn't involve inter-device communication and simply loads the tensors for computation. for simplification, we assume no caching or kernel fusion - both of which are techniques to reduce the data movements, which end up being the bottlenecks at large sequence lengths - and we ignore the activation function between the two projections. these operations happen on all devices in parallel, so it suffices to calculate per device time spent on this.

total data size = distributed model weights + data tensors (input, intermediate, final)

distributed model weights = 2 * model_dim * hidden_dim / num_devices

data tensors = input tensor + 2 * intermediate tensor (once written, once read) + output tensor
data tensors = (batch_size * seq_len * model_dim) + 2 * (batch_size * seq_len * hidden_dim / num_devices) + (batch_size * seq_len * model_dim)
data tensors = (2 * batch_size * seq_len) * (model_dim + (hidden_dim / num_devices))

filling in the values for our setup,
total data values = (2048 * 8192) + ((2 * 8 * 16384) * (2048 + 4096)) =~ 1.63B

total data size for bfloat16 (2 bytes) = 1.63B values * 2 bytes = `3.25 GB`

now, the memory bandwidth for h100 sxm is `3.35 TB/s` which means the time spent in data movement from hbm to sms = `0.97 ms`.

### communication: the all-reduce operation

this is the inter-device communication stage at the end, and the type of interconnect plays a huge role in the time spent here. the data movement will involve moving the partial sum tensors, each containing batch_size * seq_len * model_dim = 8 * 16384 * 2048 =~ 268M values, or `0.54 GB` in bfloat16. when there are multiple devices, and depending on the topology, the time depends on the algorithm (ring / tree) used by the communications library. for a ring all-reduce, each device sends 2 * (n - 1) / n times the tensor size, which for our n = 2 devices is exactly one tensor size: `0.54 GB` sent (and the same received) per device.

the h100 specsheet quotes bidirectional bandwidths of `900 GB/s` for nvlink and `128 GB/s` for pcie gen-5. since each device sends and receives at the same time, the relevant figure is the per-direction bandwidth: `450 GB/s` and `64 GB/s` respectively. this makes the time taken for each of these interconnects = `1.19 ms` and `8.39 ms` respectively: clearly demonstrating the importance of higher bandwidth connections for tensor parallelism. furthermore, assuming an ethernet bandwidth of `25 GB/s` per direction (200 GbE, common for hpc clusters), the time spent on this stage becomes `21.5 ms` making it prohibitively slow. note that these are best-case numbers: real collectives typically reach only a fraction of the peak bandwidth.

### compute operations: the matrix multiplications

the number of operations are measured in FLOPs (floating point operations). for each device, we have 2 matrix multiplications: a model_dim to hidden_dim / num_devices projection, followed by a hidden_dim / num_devices to model_dim projection. number of flops for a matrix multiplication = 2 * input_dim for each element of output tensor.

in our case, the up-projection has hidden_dim / num_devices output elements per token, each costing 2 * model_dim flops, and the down-projection has model_dim output elements per token, each costing 2 * hidden_dim / num_devices flops:

flops per token = (2 * model_dim * hidden_dim / num_devices) + (2 * (hidden_dim / num_devices) * model_dim)
flops per token = 4 * model_dim * hidden_dim / num_devices = 4 * 2048 * 4096 =~ 33.6M
total flops = batch_size * seq_len * flops per token
total flops = 8 * 16384 * 33.6M =~ `4.4 teraflops`

for the bfloat16 tensor core, the h100 sxm device has a peak compute power of `989 teraflops / s` for dense matrices (the 1979 teraflops / s on the specsheet assumes sparsity, which doesn't apply here), which makes the total compute time = `4.45 ms`. real kernels typically reach only 50-70% of peak, so expect somewhat more in practice.

### putting it together

| interconnect | data movement | all-reduce | compute | total | communication share |
|---|---|---|---|---|---|
| nvlink | 0.97 ms | 1.19 ms | 4.45 ms | 6.6 ms | ~18% |
| pcie gen-5 | 0.97 ms | 8.39 ms | 4.45 ms | 13.8 ms | ~61% |
| ethernet | 0.97 ms | 21.5 ms | 4.45 ms | 26.9 ms | ~80% |

on nvlink, communication is a minor cost; on pcie it is already the largest single component, and on ethernet it dominates the layer. worth remembering that the all-reduce sits on the critical path in tensor parallelism: the next layer needs its result, so unlike in data parallelism, this time is largely not hidden behind computation.

## pipeline parallelism for inference

both data and tensor parallelism have straightforward applications to inference: the former allows independent processing of batches, and the latter provides an abstracted form of a distributed model that works in a similar way as in training. the same is not true for pipeline parallelism, where much of the complexity in training comes from the careful scheduling of competing forward and backward passes. instead of a backward pass, we have potentially multiple forward passes over the model for auto-regressive generation, which warrants its own scheduling design.

assume that we have batches of data queuing up for inference on a model distributed over a series of devices. inference starts from device-0, and as soon as a batch passes over the first device, we begin processing the next batch. this is quite similar to the forward pass during training, where a batch closely trails the batch that came before it over the series of devices. for a single-pass model, like a classifier, the inference task for a batch is done once it passes through all the devices.

for an auto-regressive model, however, each pass only emits a single token, which must be fed back to device-0 to start the processing of the next token. the first pass for a batch is the prefill, which processes the entire prompt and fills the kv-cache; every later pass is a decode step that processes only the newly generated token. with a kv cache, only the batch of new tokens is sent back to device-0 (not the whole sequences), and each device keeps the kv cache for its own layers, so the cache never moves between devices. what crosses stage boundaries is a small activation tensor (about `b * d` values per decode step). this loop continues until a stopping condition is met (usually a max token count or the generation of an end token).

note that a single batch occupies only one device at a time, since its next pass depends on the previous one. to keep all p stages busy, we need roughly p batches in flight in the ring at any moment. otherwise, the devices sit idle, which is the inference version of the pipeline bubble.

for most cases, we also want the looped-back input to skip the queue at device-0, or else a long queue could severely impact the inference time of the batch. this priority has a cost, however: if looped-back batches always go first, they can starve the queue of new requests and increase their time to first token, so the scheduler needs some fairness policy. a batch can be removed from the ring once all sequences in the batch have met their end conditions. for further optimization, we can combine this with continuous batching, where we emit a sequence from the batch when it's done and replace it with another sequence waiting in the queue.

finally, the stages should be load balanced, since the slowest stage sets the pace of the whole pipeline. layers are therefore not always divided equally: the first stage also holds the embedding and the last stage holds the language modeling head and sampling, so these stages are often assigned fewer transformer layers to compensate.

## sequence parallelism

sequence parallelism is a relatively recent paradigm being built to tackle the growing context sizes of large language models. with sequence lengths going well into millions of tokens, splitting compute along the length helps in efficient training and inference at scale. different approaches have been used by different labs to solve this problem, and the nuances of each deserve an in-depth look. the systems designed to work with such long sequences are truly innovative and are at the cutting edge of the modern distributed machine learning stack. meta's llama 3 was trained across 16000 devices using 4d-parallelism. there are 3 popular approaches: ulysses (by deepspeed), ring attention (pieter abbeel's lab in uc berkeley), and megatron-sp (by nvidia). we'll cover the first two.

### deepspeed ulysses

paper: [system optimizations for enabling training of extreme long sequence transformer models](https://arxiv.org/pdf/2309.14509)

we'll discuss how ulysses is implemented individually before covering its usage alongside other paradigms. in this mode of parallelism, the model is replicated on each device (degree of parallelism = `P`), and the sequence is split along the tokens such that for a sequence of length `s`, each device gets a contiguous slab of `s/P` tokens. most operations in transformers can be applied independently on these distributed tokens: the entire feed-forward layer, the qkv projections, the output projections, layer norms, etc. only the self-attention function requires values stored across devices. here, the computation proceeds by switching from a sequence-dimension split to a head-dimension split for the attention function and goes back to the sequence-dimension alignment after that. two small details: rotary embeddings must use the global positions of each device's token slab (not local indices from 0 to `s/P - 1`), and the loss is computed on each device's own tokens and combined across devices.

after the qkv projection stage, each device holds the QKV vectors for each attention head but for only a fraction of the sequence. each tensor at every device is of the shape `batch_size, seq_len / P, num_heads, d_head`. at this point, we can split this tensor along the num_heads dimension and use the all-to-all communication primitive such that the resultant tensor at each device is `batch_size, seq_len, num_heads / P, d_head` (obviously, this requires the number of heads to be divisible by the degree of sequence parallelism). the self-attention function can now be applied at each device independently, since each device contains the entire sequence, albeit for a fraction of the heads. this also balances the causal-mask work across devices, since every device attends over the full sequence for its own heads. after the resultant representations for each head are obtained, an all-to-all operation resets the orientation along the sequence length dimension.

implementing ulysses-style sequence parallelism involves 2 all-to-all rounds per transformer layer in the forward pass: one before attention (with q, k, and v fused into a single call) and one after it, on the attention output. the backward pass mirrors these with 2 more all-to-all operations per layer. like tensor parallelism, this mode is communication heavy, so it is often placed within a node, although all-to-all traffic is more tolerant of slower links than tensor parallelism's all-reduces, so running it across nodes is also feasible. the degree of parallelism is capped by the number of heads, since it must divide `num_heads` (with grouped-query attention, it is limited by the number of kv heads instead; implementations can replicate kv heads to go beyond this, at the cost of extra memory and communication). recall that tensor parallelism involves 2 all-reduce operations per transformer layer in the forward pass. tensor parallelism's communication volume per device does not shrink as the degree of parallelism grows, as it transfers the partial-sum tensors which are of the same size as the resultant tensor. in ulysses, each device sends and receives only about `1/P` of the activation tensor in each all-to-all, so the per-device communication volume stays roughly constant if the sequence length and the degree of parallelism grow together.

there is one more communication step in training that the all-to-all operations do not cover: gradient synchronization. the weights are replicated, but each device only processes its own slab of tokens, so each device computes a partial gradient for every parameter. the gradient of a weight is a sum over all tokens, and the tokens are spread across the `P` devices, so these partial gradients must be summed across the sequence-parallel group once per optimizer step (an all-reduce, or a reduce-scatter if the optimizer states are sharded). when ulysses is combined with data parallelism, this reduction runs over the combined sequence-parallel and data-parallel group. the volume is that of the whole model's gradients regardless of the sequence length. it is typically overlapped with the backward pass by reducing gradients in buckets as they become ready. since this cost is paid once per step and does not depend on `s`, it is amortized over more tokens as sequences get longer, which is part of why ulysses suits long-context training.

while tensor parallelism splits the large mat-mul operations (and the activations inside them), the layer norms, residual adds, and activations at block boundaries are replicated at each device. for long sequences, the number of activations grows proportionally with the sequence length, so this replicated part of the activation memory still grows with `s`. ulysses shards the activations by `P`, which makes the activation memory more manageable, but it pays for this by replicating the weights. therefore, the real trade-off is weight memory vs activation memory, and in practice we often use the two in conjunction. when the weights are too large to replicate, ulysses is combined with ZeRO-3/FSDP to shard them, at the cost of extra communication: parameter all-gathers before each layer's forward and backward computation, and gradient reduce-scatters in place of the all-reduce described above. the flops per device are the same for both techniques (other than the duplicated layer-norms and residual-adds), since both split the total work into `P` shards, although the mat-mul shapes differ: sequence parallelism runs full-size weight matrices on `s/P` tokens, while tensor parallelism runs `1/P`-size weight matrices on all `s` tokens.

during inference, ulysses is largely restricted to being used for the pre-fill stage. in decode, there is only one new token per sequence, so there is no sequence dimension left to split, and the all-to-all operations have nothing to work with. replicating the weights is also a poor fit for a memory-bound stage: each device would stream the entire model's weights at every step instead of `1/P` of them. the kv cache, on the other hand, can still be sharded by heads, as in tensor parallelism.

### combining ulysses and tensor parallelism

deepspeed ulysses requires the model to be replicated on every device. when the model doesn't fit on a single device, we combine it with other techniques. pipeline and data parallelism sit higher in the stack and can be layered on trivially. zero-3/fsdp shards the model weights and obtains them just in time with all-gathers, and with weight sharding ulysses can even be used on its own, without tensor parallelism. nonetheless, combining tensor parallelism with ulysses gives a very elegant, mesh-like system within a node, and it lets us trade weight memory, activation memory, and communication against each other.

#### the device mesh

we split the gpus in a node into a 2d mesh: a sequence-parallel degree `sp` and a tensor-parallel degree `tp`, with total gpus = `sp * tp`. each device has a coordinate `(sp_rank, tp_rank)`, and two kinds of process groups follow from it:

- **tensor-parallel groups:** the `tp` devices that share the same `sp_rank`. there are `sp` of them. they split the weights of every layer, exactly as in ordinary tensor parallelism.
- **sequence-parallel groups:** the `sp` devices that share the same `tp_rank`. there are `tp` of them. they split the sequence, and the ulysses all-to-alls run inside them.

as an example, take 8 gpus with `tp = 2` and `sp = 4`: there are 4 tensor-parallel groups of 2 devices each, and 2 sequence-parallel groups of 4 devices each. the two extremes recover the pure techniques: `sp = 1` is plain tensor parallelism, and `tp = 1` is plain ulysses.

in terms of what each device holds, the weights are sharded `tp` ways within a tensor-parallel group, and each shard is replicated across the `sp` groups. the sequence is split `sp` ways, so each device works on `s / sp` tokens, and tokens are replicated across the `tp` devices in a group, as in ordinary tensor parallelism.

#### the forward pass through one layer

1. **input and norms.** the sequence is split into `sp` contiguous slabs. every device in tensor-parallel group `r` holds slab `r` with the full hidden dimension, shape `(b, s/sp, d)`. layer norms and residual adds are token-wise, so they run locally. they are replicated across the `tp` devices of a group.
2. **qkv projections.** as in tensor parallelism, the weights are split by columns, which means by heads: each device computes q, k, and v for its `nh / tp` heads. but it only does this for its own `s / sp` tokens, so each device holds tensors of shape `(b, s/sp, nh/tp, d_head)`. across the mesh this is a block grid of `sp` sequence slabs by `tp` head groups.
3. **first all-to-all (inside each sequence-parallel group).** each device exchanges data only with the `sp` devices that have the same `tp_rank`, which hold the same heads for other slabs. one all-to-all converts a sequence split into a head split, giving each device the shape `(b, s, nh/(sp*tp), d_head)`: the entire sequence, for `nh / (sp * tp)` heads. note that this is a separate all-to-all per sequence-parallel group (`tp` of them in parallel), not a single joint operation over the whole node.
4. **attention.** each device runs full-sequence attention for its own heads, with no further communication.
5. **second all-to-all.** the same groups exchange data again to return to the `(b, s/sp, nh/tp, d_head)` layout.
6. **output projection and ffn.** the weights are tensor-parallel: the output projection is split by rows, the ffn's first matrix by columns and its second by rows. each of these blocks ends with an **all-reduce inside the tensor-parallel group**, but on only `s / sp` tokens. so 2 all-reduces (after attention and after the ffn) plus 2 all-to-alls per layer in the forward pass.

the rest of the layer (residual adds, norms) proceeds locally on `s / sp` tokens.

#### memory and compute

- **weights:** each device holds `1 / tp` of the model. this is `sp` times more than tensor parallelism over all `sp * tp` devices would need, and it is the price of using sequence parallelism.
- **activations:** activations outside the attention function cover `s / sp` tokens, so they are sharded `sp` ways. note that within a tensor-parallel group the layer norm inputs and block outputs are still replicated across the `tp` devices.
- **flops:** the work per device is the same as with `sp * tp` way tensor parallelism, apart from the replicated layer norms and residual adds.

#### gradient synchronization in training

the weights of a tensor-parallel shard are replicated across the `sp` groups, and each group only sees its own slab of tokens, so each device computes a partial gradient for its shard. these must be summed across the `sp` devices that hold the same shard (the sequence-parallel group, plus the data-parallel replicas if any), once per optimizer step. the volume is only `1 / tp` of the model's gradients per device, and it is typically overlapped with the backward pass. if zero-3/fsdp is added, this becomes a reduce-scatter, with parameter all-gathers before each layer's compute.

#### constraints and placement

- **heads:** the head count must be divisible by `sp * tp`. with grouped-query attention, the limit is the number of kv heads, unless kv heads are replicated, which costs extra memory and communication.
- **placement:** tensor parallelism sends a collective on the critical path of every block, so the tensor-parallel group should sit on the fastest links, within an nvlink domain. the sequence-parallel groups come next and are more tolerant of slower links. pipeline and data parallelism are placed outside these.
- **inference:** as with ulysses alone, this combination is mostly useful for prefill. in decode there is one token per sequence, so there is no sequence dimension to shard.

### ring attention

paper: [ring attention with block-wise transformers for near-infinite context](https://arxiv.org/abs/2310.01889)

we saw that ulysses keeps the communication size per device from growing with increasing sequence lengths, as long as the device count also increases proportionally. the focus of ring attention is different: it tries to make communication and computation concurrent, so that the former hides behind the latter and the communication costs don't significantly impact the overall throughput, during both training and inference.

ring attention also starts with each device holding a copy of the entire model and a contiguous fraction of the sequence. the dense projection layers proceed independently; where it differs from ulysses is in its handling of the attention function. at this stage, each device `i` holds the tensors `q_i, k_i, v_i`. to obtain the attention output for its chunk of the sequence, each device needs access to the key-value pairs stored at the other devices: the queries of a token must attend to the keys of all tokens in the sequence to obtain the similarity tensor (`Q @ K^T`), which is followed by a mat-mul with all of the values.

this is implemented by placing the devices in a logical ring. each device computes a part of the similarity tensor using the key-value block it currently holds. after that computation, the key-value block is rotated: device `i` passes its block to device `i+1` and receives the block of device `i-1`. this is followed by another round of computation on the newly received block, then another rotation, and so on. after `P` compute steps (and `P - 1` transfers), every query block has attended to every key-value block, and each device has the exact attention output for the part of the sequence it holds. note that no device ever holds the whole key-value sequence: at any moment it holds only its own block and the one being received, which is why the memory per device stays proportional to `s/P`.

a vanilla implementation would defeat the purpose of sharding along the sequence dimension: gathering all keys and values would need full-length `K` and `V` at every device, plus an `(s/P) x s` similarity matrix per head. to counter this, ring attention uses a block-wise implementation of attention that processes key-value blocks as they stream in, so the similarity scores are computed tile by tile on-chip and are never stored in full: the largest score tensor that ever exists is a single tile, and memory per device stays proportional to `s/P`. the blocks can be handled one after another because of online softmax: each device keeps a running maximum and normalizer along with its running output, and rescales them as each new block arrives, so the final result is exact, not approximate. flash attention uses the same principle to reduce memory spikes and memory traffic within a single device; ring attention applies it across devices.

the rotation of key-value blocks runs in parallel with the computation on the current block. each step does compute proportional to `(s/P)^2` and transfers data proportional to `s/P`, so the compute-to-communication ratio improves as each device holds more tokens. for a sufficiently large per-device chunk, the communication hides completely behind the computation and doesn't show up in the overall throughput.

#### trade-offs

- **communication volume:** each device sends about `2 * s * d` elements of keys and values per layer (for mha, batch size 1), and this does not shrink as `P` grows. that is more than ulysses sends, but it is hidden behind compute, which is the design bet of ring attention. with grouped-query attention, only the kv heads are sent, which reduces the traffic.
- **no head-count limit:** ulysses caps the degree of parallelism at the number of heads (or kv heads). ring attention shards only the sequence, so `P` is limited by the sequence length and the overlap condition instead. this is its main practical advantage for very long contexts, and it also works across nodes, since overlapped point-to-point transfers tolerate slower links better than all-to-alls do.
- **causal-mask imbalance:** with contiguous slabs and a causal mask, the first device only needs its own block, while the last needs all of them, so a large part of the work falls on masked blocks and the load is uneven across devices. fixes assign non-contiguous pieces to each device, such as striped attention or a zigzag assignment where each device holds one early chunk and one late chunk.
- **backward pass:** it rotates the key-value blocks again and also circulates the partial gradients for keys and values, so it moves roughly twice the traffic of the forward pass.
- **inference:** ring attention fits the pre-fill stage. in decode, a kv cache sharded along the sequence is used differently: the single new query is sent to every device, each device attends over its shard of the cache, and the partial results are merged using their stored normalizers.
