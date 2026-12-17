# CS499: Advanced AI LARPing - Master Topic List

This is the full syllabus of topics for the course, grouped into units of related concepts.
It is the "what"; `course_format.md` is the "how".
Resources named here are all free; paid books and courses are deliberately left out.
It was assembled from current university curricula (Stanford CS336/CS224N/CS231n/CS234, Berkeley CS285, CMU 10-414 Deep Learning Systems, MIT 6.5940), industry practice as of December 2026, and the user's transcript.

## Legend

Every topic carries a depth tag calibrated to the user's background:

- **[S] Skim** - already covered by prior coursework or projects; a short refresher plus a quick tutor check is enough.
- **[R] Refresh + extend** - partially known; review the basics quickly, then go well past what was covered in class.
- **[D] Deep** - new and core; full lecture, problem set, and lab.
- **[N] Niche** - specialized, but useful for standing out; covered in depth as an optional "rabbit hole" section.

## Background calibration (from transcript, resume, and project folders)

Strong foundations, so these get [S] or [R]:

- Proof-based math: discrete math (M 325K, CS 311), number theory, abstract algebra, real analysis I-II, point-set topology.
- Linear algebra and matrix theory (M 341), ODEs with linear algebra (M 427J), vector calculus (M 427L, Marsden-Tromba: gradients, Jacobians, Lagrange multipliers, multivariable Taylor).
- Probability I (M 362K) and stochastic processes (M 362M: Markov chains, birth-death processes), plus quant interview prep covering estimation, hypothesis testing, and regression.
- Algorithms and complexity (CS 331, Kleinberg-Tardos: greedy, divide and conquer, DP, network flow, NP-completeness), data structures (CS 314).
- Computer organization and architecture (CS 429: C, AArch64 assembly, pipelining, cache hierarchy, memory hierarchy).
- Operating systems (CS 439: concurrency and synchronization, virtual memory, file systems, networked and distributed systems at a brief level).
- Game theory (CS 378: Nash equilibria, mixed strategies, extensive-form games, subgame perfection, signaling, bargaining, auctions).
- Projects: alpha-beta minimax with Zobrist hashing and a genetic algorithm (Mokubot), LightGBM with leakage-safe walk-forward validation, C/OpenMP search code, full-stack Next.js apps, a work trial building RL environments.

Gaps, so these get [D] even where they sound basic:

- No formal ML, statistics, optimization, numerical analysis, information theory, or compilers course.
- No GPU programming, no networking course, distributed systems only briefly.
- Systems coursework (CS 429, CS 439) is the least solid area relative to the math, so systems-heavy units re-derive their prerequisites instead of assuming them.
- Algebraic topology (M 382C) and quadratic forms (M 375T) were dropped, so nothing here depends on them.

---

## Unit 0: Orientation and Toolchain

**Why:** Every later unit assumes fluent tensor programming, a reproducible environment, and access to GPUs.

### 0.1 Environment and workflow
- Python packaging with `uv`, virtual environments, lockfiles [D]
- WSL2 and Linux fundamentals for ML work (shell, `tmux`, `ssh`, `htop`, `nvtop`, file permissions) [R]
- Git workflows for experiments (branches per experiment, tagging runs) [S]
- Jupyter versus scripts: when to use each [R]
- Cloud GPUs: Colab, Kaggle, Modal, RunPod, Lambda, Vast.ai; spot versus on-demand; SSH into a rented H100; cost discipline [D]
- Remote development (VS Code Remote-SSH, syncing code and data, persistent volumes) [D]

### 0.2 Numerical Python
- NumPy arrays, dtypes, strides, views versus copies, broadcasting rules [D]
- Vectorization and why Python loops are slow [R]
- `einsum` and `einops` as a language for tensor shapes [D]
- PyTorch tensors, devices, autograd basics, `nn.Module`, `DataLoader` [D]
- JAX basics: pure functions, `jit`, `grad`, `vmap`, PRNG keys [D]

### 0.3 Experiment hygiene
- Seeding and determinism (and why GPU nondeterminism exists) [D]
- Experiment tracking (Weights and Biases, TensorBoard), config management (Hydra, dataclasses) [D]
- Plotting results honestly (error bars, multiple seeds, log scales) [D]
- How to read an ML paper (three-pass method, reading figures first, finding the actual contribution) [D]

---

## Unit 1: Mathematics for Machine Learning

**Why:** Deep learning is applied linear algebra, probability, and optimization; the gaps here (statistics, optimization, information theory, numerics) are exactly what ML papers lean on.

### 1.1 Linear algebra for ML
- Vector spaces, bases, rank, nullspace, eigendecomposition [S]
- Inner products, orthogonality, projections, Gram-Schmidt, QR [S]
- Singular value decomposition: geometry, Eckart-Young low-rank approximation, pseudoinverse [R]
- Positive semidefinite matrices, quadratic forms, Cholesky [R]
- Matrix norms (operator, Frobenius, nuclear, spectral), condition number [R]
- Trace tricks, Kronecker products, vectorization identities [D]
- Randomized linear algebra (random projections, sketching, randomized SVD) [N]
- Low-rank structure in neural networks (why LoRA works) [D]

### 1.2 Matrix calculus and automatic differentiation math
- Gradients, Jacobians, Hessians of vector and matrix functions [R]
- Matrix calculus identities (derivative of `Wx`, `x^T A x`, log-det, softmax, layer norm) [D]
- Chain rule as composition of linear maps; forward-mode (JVP) versus reverse-mode (VJP) [D]
- Computational graphs and the cost of reverse mode [D]
- Implicit differentiation and differentiating through optimization [N]

### 1.3 Probability and statistics
- Random variables, distributions, expectation, variance, covariance, CLT, LLN [S]
- Multivariate Gaussians: conditioning, marginalization, linear transformations [R]
- Exponential families and sufficient statistics [D]
- Maximum likelihood, MAP, Bayesian inference, conjugate priors [D]
- Bias, variance, consistency, efficiency, Fisher information, Cramer-Rao [D]
- Hypothesis testing, confidence intervals, the bootstrap, multiple comparisons [R]
- Monte Carlo estimation, importance sampling, control variates (critical for RL) [D]
- MCMC: Metropolis-Hastings, Gibbs, Langevin dynamics, HMC [D]
- Markov chains: stationary distributions, mixing, ergodicity [S]
- Concentration inequalities (Markov, Chebyshev, Hoeffding, Bernstein, sub-Gaussian) [D]
- Measure-theoretic probability, just enough for diffusion models and RL theory [N]

### 1.4 Information theory
- Entropy, cross-entropy, KL divergence, mutual information [D]
- Why cross-entropy loss is maximum likelihood; bits-per-byte and perplexity [D]
- Compression equals prediction (arithmetic coding, language models as compressors) [D]
- f-divergences, Jensen-Shannon, Wasserstein distance [D]
- Rate-distortion and the information bottleneck [N]
- Minimum description length [N]

### 1.5 Optimization
- Convex sets and functions, first and second-order conditions [D]
- Gradient descent convergence rates (smooth, strongly convex, nonconvex stationarity) [D]
- Stochastic gradient descent: noise, variance, step-size schedules [D]
- Momentum, Nesterov acceleration, heavy ball as a dynamical system [D]
- Adaptive methods: AdaGrad, RMSProp, Adam, AdamW, why decoupled weight decay matters [D]
- Second-order and preconditioned methods: Newton, quasi-Newton (L-BFGS), natural gradient, K-FAC, Shampoo, SOAP [D]
- Orthogonalized updates: Muon and Newton-Schulz iteration, spectral-norm steepest descent [D]
- Lagrange multipliers, KKT conditions, duality [R]
- Constrained optimization and projected gradient [D]
- Zeroth-order and evolutionary optimization (CMA-ES, evolution strategies, connection to Mokubot's GA) [R]
- Gradient flow and the ODE view of optimizers [N]

### 1.6 Numerical computing
- IEEE 754 floating point: representation, rounding, ulps, catastrophic cancellation [R]
- Low-precision formats: FP16, BF16, TF32, FP8 (E4M3, E5M2), FP4, microscaling (MXFP8, MXFP4, NVFP4) [D]
- Numerically stable primitives: log-sum-exp, stable softmax, stable cross-entropy, Welford variance [D]
- Stochastic rounding and Kahan summation [N]
- Iterative linear solvers and conjugate gradient [N]

### 1.7 Learning theory
- PAC learning, VC dimension, Rademacher complexity [D]
- Bias-variance tradeoff and why it breaks for deep nets (double descent, benign overfitting) [D]
- Implicit regularization of SGD, flat versus sharp minima [D]
- Neural tangent kernel and the lazy versus feature-learning regimes [N]
- Mean-field limits and maximal update parametrization (muP) theory [N]
- Grokking and phase transitions in training [N]

### 1.8 High-dimensional geometry
- Concentration of measure, near-orthogonality of random vectors [D]
- Johnson-Lindenstrauss lemma [D]
- Why nearest-neighbor search is hard in high dimensions [D]
- Superposition intuition: packing many features into few dimensions [D]

**Key resources:** Mathematics for Machine Learning (Deisenroth et al.), The Matrix Cookbook, Boyd and Vandenberghe Convex Optimization (free PDF and Stanford EE364A videos), MacKay Information Theory Inference and Learning Algorithms (free PDF), 3Blue1Brown Essence of Linear Algebra and Essence of Calculus.

---

## Unit 2: Classical AI - Search, Planning, and Reasoning

**Why:** MCTS, game-tree search, and planning are the backbone of AlphaZero-style systems, the Tetris AI, and test-time search over LLM outputs.

### 2.1 Search
- Uninformed search (BFS, DFS, iterative deepening, uniform cost) [S]
- Informed search: A*, admissibility, consistency, IDA*, weighted A* [R]
- Heuristic design and relaxed problems [R]
- Local search: hill climbing, simulated annealing, beam search, genetic algorithms [R]
- Adversarial search: minimax, alpha-beta, move ordering, transposition tables, Zobrist hashing, iterative deepening [S]
- Expectimax and stochastic games (directly relevant to Tetris piece randomness) [D]
- Monte Carlo tree search: UCT, the bandit view of tree search, progressive widening [D]

### 2.2 Constraint satisfaction and logic
- CSPs: backtracking, arc consistency, variable ordering heuristics [D]
- SAT solving: DPLL, CDCL, and why modern SAT solvers are so good [D]
- SMT solvers (Z3) and their use in program verification [N]
- Propositional and first-order logic, resolution [R]

### 2.3 Planning
- Classical planning: STRIPS, PDDL, planning graphs [D]
- Hierarchical task networks [N]
- Planning under uncertainty (preview of MDPs and POMDPs) [D]

### 2.4 Probabilistic reasoning
- Bayesian networks, d-separation, variable elimination [D]
- Hidden Markov models: forward-backward, Viterbi [D]
- Kalman filters and particle filters [N]

**Key resources:** Berkeley CS188 lectures, notes, and projects (all free online).

---

## Unit 3: Classical Machine Learning

**Why:** Interviews still test it, baselines still matter, and every deep learning concept has a classical ancestor.

### 3.1 Supervised learning basics
- Empirical risk minimization, loss functions, train/validation/test splits [R]
- Linear regression: least squares, normal equations, geometric view, ridge, lasso [R]
- Logistic regression, softmax regression, cross-entropy derivation [D]
- Generalized linear models [D]
- Regularization as priors (L2 = Gaussian prior, L1 = Laplace prior) [D]

### 3.2 Kernel methods and margins
- Support vector machines: hard and soft margin, the dual, hinge loss [D]
- Kernel trick, RKHS intuition, representer theorem [D]
- Gaussian processes for regression [D]

### 3.3 Trees and ensembles
- Decision trees, impurity measures [S]
- Bagging and random forests [S]
- Gradient boosting (XGBoost, LightGBM internals: histogram splits, leaf-wise growth) [R]
- Stacking and model blending [S]

### 3.4 Unsupervised learning
- k-means, k-means++, Lloyd's algorithm convergence [R]
- Gaussian mixture models and the EM algorithm (derivation via ELBO) [D]
- PCA (from SVD), probabilistic PCA [R]
- t-SNE, UMAP, and how to not misread them [D]
- Density estimation, kernel density estimation [D]
- Anomaly detection [N]

### 3.5 Evaluation and practice
- Cross-validation, time-series validation, leakage [S]
- Classification metrics: precision, recall, F1, ROC-AUC, PR-AUC [R]
- Calibration: reliability diagrams, temperature scaling, Brier score [D]
- Class imbalance [R]
- Feature engineering and feature importance (permutation, SHAP) [R]

**Key resources:** Bishop Pattern Recognition and Machine Learning, Hastie et al. Elements of Statistical Learning, Murphy Probabilistic Machine Learning (books 1 and 2), Stanford CS229 notes.

---

## Unit 4: Deep Learning Foundations

**Why:** Everything modern is built on these mechanics; understanding them from scratch is what separates engineers who can debug training from those who cannot.

### 4.1 Neural networks from scratch
- Perceptron and its limits, multilayer perceptrons [D]
- Universal approximation theorems and what they do not say [D]
- Backpropagation derived by hand, then as reverse-mode autodiff [D]
- Building a scalar autograd engine (micrograd-style) [D]
- Building a tensor autograd library with broadcasting-aware gradients [D]

### 4.2 Components
- Activation functions: sigmoid, tanh, ReLU, GELU, SiLU/Swish, gated units (GLU, SwiGLU) [D]
- Weight initialization: variance preservation, Xavier/Glorot, He/Kaiming, orthogonal init [D]
- Normalization: BatchNorm, LayerNorm, RMSNorm, GroupNorm; pre-norm versus post-norm [D]
- Residual connections and the gradient highway [D]
- Dropout, stochastic depth, weight decay, label smoothing, data augmentation [D]

### 4.3 Training in practice
- Learning rate schedules: warmup, cosine, linear decay, warmup-stable-decay (WSD) [D]
- Batch size, gradient accumulation, gradient clipping [D]
- Mixed precision training and loss scaling [D]
- Loss landscapes, saddle points, edge of stability [N]
- Debugging neural nets: overfit one batch, check initial loss, visualize activations and gradients, dead units [D]
- Hyperparameter search strategies (random, Bayesian, successive halving) [D]
- Karpathy's "recipe for training neural networks" mindset [D]

### 4.4 Convolutional networks
- Convolution as a structured linear map, equivariance, receptive fields [D]
- Pooling, strides, padding, dilated and depthwise-separable convolutions [D]
- Architectures: LeNet, AlexNet, VGG, Inception, ResNet, DenseNet, EfficientNet, ConvNeXt [D]
- im2col and how convolutions are actually computed [D]
- Transfer learning and fine-tuning [D]
- Object detection and segmentation overview (YOLO, U-Net, Mask R-CNN) [N]

### 4.5 Recurrent networks
- RNNs, backpropagation through time, vanishing and exploding gradients [D]
- LSTMs and GRUs: gating as a fix [D]
- Sequence-to-sequence models, teacher forcing [D]
- Bahdanau and Luong attention (the origin of attention) [D]

### 4.6 Representation learning
- Word embeddings: word2vec (skip-gram, negative sampling), GloVe [D]
- Autoencoders, denoising autoencoders [D]
- Contrastive learning basics (InfoNCE) [D]

**Key resources:** Goodfellow et al. Deep Learning, Prince Understanding Deep Learning, Zhang et al. Dive into Deep Learning, Nielsen Neural Networks and Deep Learning, Karpathy "Neural Networks: Zero to Hero", Stanford CS231n.

---

## Unit 5: Transformers and Modern Architectures

**Why:** The transformer is the core primitive of the entire field; the goal is to be able to write one from a blank file and explain every design decision.

### 5.1 Tokenization
- Characters, words, subwords; why tokenization matters [D]
- Byte-pair encoding (BPE) from scratch, byte-level BPE, regex pre-tokenization [D]
- WordPiece, Unigram LM, SentencePiece [D]
- Tokenizer pathologies (glitch tokens, arithmetic, multilingual inefficiency, trailing whitespace) [D]
- Tokenizer-free and byte-level models (Byte Latent Transformer) [N]

### 5.2 The transformer
- Scaled dot-product attention derived from first principles; why the sqrt(d) scaling [D]
- Multi-head attention as an ensemble of subspaces [D]
- Causal masking, padding masks [D]
- Feed-forward blocks as key-value memories [D]
- Residual stream view of the transformer [D]
- Encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5) and their objectives (MLM, causal LM, span corruption) [D]
- Parameter and FLOP counting for a transformer by hand [D]

### 5.3 Positional information
- Sinusoidal and learned absolute positions [D]
- Relative positions, ALiBi [D]
- Rotary position embeddings (RoPE) derived [D]
- Context length extension: position interpolation, NTK-aware scaling, YaRN [D]
- NoPE and the "do we even need positions" question [N]

### 5.4 Modern LLM block design
- Pre-norm with RMSNorm, SwiGLU FFNs, no biases, tied versus untied embeddings [D]
- QK-norm, logit soft-capping, z-loss for stability [D]
- Multi-query (MQA) and grouped-query attention (GQA) [D]
- Multi-head latent attention (MLA, DeepSeek) [D]
- Sliding window and local-global hybrid attention [D]
- Sparse attention and native sparse attention [N]

### 5.5 Mixture of experts
- Sparse MoE: router, top-k gating, capacity factor, token dropping [D]
- Load balancing losses and auxiliary-loss-free balancing [D]
- Fine-grained and shared experts (DeepSeekMoE) [D]
- Expert parallelism preview [D]
- MoE training instabilities and router z-loss [N]

### 5.6 Beyond quadratic attention
- Linear attention and the kernel view [D]
- State space models: S4, the HiPPO idea, Mamba (selective SSMs), Mamba-2 (state space duality) [D]
- RWKV, RetNet, gated linear attention, DeltaNet family [N]
- Hybrid architectures (attention plus SSM layers) [D]
- Diffusion language models and non-autoregressive generation [N]
- Multi-token prediction objectives [D]

### 5.7 Decoding
- Greedy, beam search, temperature, top-k, top-p (nucleus), min-p [D]
- Repetition penalties and why they are hacks [D]
- KV caching and why decode is memory-bound [D]

**Signature project:** a GPT-2-class model written from an empty file (tokenizer, model, training loop, sampling), then the same model with modern upgrades (RoPE, RMSNorm, SwiGLU, GQA), trained on real data.

**Key resources:** "Attention Is All You Need", Karpathy nanoGPT and "Let's build GPT", The Annotated Transformer, Anthropic "A Mathematical Framework for Transformer Circuits", Stanford CS336 and CS224N lectures, 3Blue1Brown's neural network and transformer videos.

---

## Unit 6: Pretraining

**Why:** "Pretraining" is where models get their knowledge; knowing how data, scale, and compute interact is the core of frontier-lab work.

### 6.1 Data
- Where pretraining data comes from: Common Crawl, code (GitHub, Stack), books, papers, curated sources [D]
- HTML extraction, language identification, heuristic filtering (Gopher, C4 rules) [D]
- Deduplication: exact, MinHash LSH, suffix arrays [D]
- Model-based quality filtering (FineWeb-Edu classifier, DCLM) [D]
- PII removal, toxicity filtering, licensing and copyright issues [D]
- Data mixtures and mixture optimization (DoReMi, RegMix) [D]
- Synthetic pretraining data and rephrasing [D]
- Benchmark contamination and decontamination [D]
- Data loading at scale: tokenized shards, streaming, packing, attention masking across documents [D]

### 6.2 Scaling laws
- Kaplan scaling laws, then Chinchilla compute-optimal scaling [D]
- Fitting scaling laws yourself: IsoFLOP curves, power-law fits, extrapolation pitfalls [D]
- Over-training for inference efficiency (why Llama-class models train far past Chinchilla) [D]
- Data-constrained scaling and repeated epochs [D]
- Emergent abilities: real or metric artifact [D]
- Scaling laws for downstream tasks, MoE, and precision [N]

### 6.3 Training recipes
- Compute accounting: 6ND FLOPs, MFU, hardware FLOPs versus model FLOPs [D]
- Hyperparameter transfer across scale (muP, u-muP, CompleteP) [D]
- Batch size scaling and the critical batch size [D]
- Learning-rate schedules at scale (WSD, cooldown, annealing on high-quality data) [D]
- Training instabilities: loss spikes, attention logit growth, fixes [D]
- Checkpointing, resumption, and deterministic data order [D]

### 6.4 Training phases
- Pretraining, mid-training, annealing, long-context extension [D]
- Code and math-heavy mid-training [D]
- Multilingual pretraining [N]
- Continued pretraining and domain adaptation [D]
- Distillation during pretraining (logit distillation from a teacher) [D]

### 6.5 Evaluating base models
- Perplexity and bits-per-byte across tokenizers [D]
- Benchmarks: MMLU and successors, HellaSwag, ARC, GSM8K, HumanEval, MATH, GPQA, and how saturation happens [D]
- Few-shot evaluation, prompt sensitivity, log-likelihood versus generation-based scoring [D]
- Eval harnesses (lm-evaluation-harness) [D]

### 6.6 Case studies
- GPT-2/3, Chinchilla, Llama 1-4, OLMo (fully open), DeepSeek V3/V4, Qwen, Gemma, Kimi; what each changed [D]
- Reading a frontier technical report critically [D]

**Signature project:** end-to-end pretraining on free GPUs (Kaggle/Colab): a TinyStories-scale model in a few hours, then a GPT-2-small-class model on filtered web text across multiple checkpointed sessions, with a mini scaling law fitted from a sweep of tiny models.

**Key resources:** Stanford CS336, Chinchilla paper, FineWeb and DCLM papers, OLMo papers, DeepSeek-V3 technical report, Karpathy nanochat, the modded-nanoGPT speedrun.

---

## Unit 7: GPU Architecture and Kernel Programming

**Why:** Performance engineering on GPUs is one of the scarcest and best-paid skills in the field, and it builds directly on CS 429's memory hierarchy.

### 7.1 Hardware fundamentals
- CPU versus GPU design philosophy: latency versus throughput [D]
- NVIDIA GPU anatomy: SMs, warps, SIMT, warp schedulers, CUDA cores, tensor cores [D]
- Memory hierarchy: registers, shared memory, L1, L2, HBM; bandwidths and latencies [D]
- The roofline model and arithmetic intensity [D]
- Compute-bound versus memory-bound versus overhead-bound workloads [D]
- Generations: Ampere, Hopper, Blackwell (and what each added: TMA, wgmma, clusters, TMEM, FP4) [D]
- Interconnects: PCIe, NVLink, NVSwitch, InfiniBand, RoCE [D]

### 7.2 CUDA programming
- Kernels, threads, blocks, grids, indexing [D]
- Memory coalescing [D]
- Shared memory tiling and bank conflicts [D]
- Occupancy, register pressure, launch configuration [D]
- Synchronization, atomics, warp-level primitives (shuffles, votes) [D]
- Parallel patterns: reduction, scan, histogram, transpose, sparse matrix-vector [D]
- Streams, events, asynchrony, CUDA graphs [D]
- Unified memory, pinned memory, host-device transfers [D]

### 7.3 Matrix multiplication deep dive
- Naive to tiled to register-blocked to vectorized SGEMM [D]
- Tensor cores: WMMA, MMA PTX instructions, wgmma on Hopper [D]
- Asynchronous copies (`cp.async`, TMA), multi-stage pipelining, warp specialization [D]
- Getting within reach of cuBLAS, and why the last 10% is hard [D]

### 7.4 Profiling and low level
- Nsight Systems and Nsight Compute; reading a roofline report [D]
- PTX and SASS basics; reading compiler output [D]
- PyTorch profiler and finding the slow op [D]

### 7.5 Kernel languages and libraries
- Triton: block-level programming model, autotuning, writing fused kernels [D]
- CUTLASS and CuTe layouts (the layout algebra) [D]
- CuTe DSL (Python), TileLang, ThunderKittens, Helion [N]
- cuBLAS, cuDNN, NCCL as black boxes worth understanding [D]

### 7.6 Kernels that matter for LLMs
- Fused softmax, LayerNorm/RMSNorm, fused cross-entropy [D]
- Online softmax derivation and FlashAttention 1, 2, 3 (and later versions) [D]
- Paged attention and decode attention kernels (FlashDecoding, split-K) [D]
- Quantized GEMM kernels (INT4/FP8 weight-only and W8A8) [N]
- MoE grouped GEMM kernels [N]

### 7.7 Other accelerators
- TPUs: systolic arrays, MXUs, ICI torus, why the programming model differs [D]
- AMD GPUs and ROCm/HIP [N]
- Trainium, Groq LPU, Cerebras wafer-scale, and other inference chips [N]
- Apple silicon and MLX for local work [N]

### 7.8 AI-assisted kernel engineering
- LLM agents that write and optimize kernels (KernelBench-style evaluation) [N]
- Correctness testing and the "correct but slow" trap [D]

**Signature project:** SGEMM from naive to a large fraction of cuBLAS performance on a free T4, then FlashAttention forward and backward in Triton, verified against PyTorch.

**Key resources:** GPU MODE lectures (which walk through Programming Massively Parallel Processors), the NVIDIA CUDA C++ Programming Guide, Modal's GPU Glossary, Simon Boehm's "How to optimize a CUDA matmul", Horace He "Making Deep Learning Go Brrrr", FlashAttention papers, the Triton tutorials, CUTLASS/CuTe docs.

---

## Unit 8: Compilers, ML Compilers, and Framework Internals

**Why:** "ML compilers" turn high-level model code into the kernels from Unit 7; this needs compiler fundamentals that were never covered.

### 8.1 Compiler fundamentals (primer, since no compilers course)
- Lexing, parsing, ASTs [D]
- Intermediate representations, three-address code, SSA form [D]
- Dataflow analysis, constant folding, dead code elimination, common subexpression elimination [D]
- Loop transformations: tiling, fusion, interchange, unrolling, vectorization [D]
- Register allocation and instruction scheduling (overview) [D]
- LLVM architecture [D]

### 8.2 Deep learning framework internals
- Tensor storage, strides, views, contiguity [D]
- PyTorch internals: the dispatcher, ATen, autograd engine, custom ops [D]
- Eager versus graph execution; tracing versus scripting [D]
- Memory allocators (caching allocator, fragmentation) [D]
- Building a mini deep learning framework (needle-style) end to end [D]

### 8.3 ML compilers
- `torch.compile`: TorchDynamo bytecode capture, AOTAutograd, TorchInductor codegen to Triton [D]
- JAX and XLA: tracing, jaxprs, HLO/StableHLO, GSPMD sharding [D]
- MLIR: dialects, progressive lowering [D]
- TVM and Halide: separating algorithm from schedule; auto-scheduling [D]
- Operator fusion strategies, memory planning, layout transformations [D]
- Autotuning and cost models [D]
- Polyhedral compilation [N]
- tinygrad as a readable end-to-end case study [N]
- Mojo and other new languages [N]

**Signature project:** a tiny tensor compiler: a graph IR, an elementwise and reduction fusion pass, and codegen to C or Triton, benchmarked against eager execution.

**Key resources:** Crafting Interpreters (free online), Cornell CS 6120 Advanced Compilers (free videos), CMU 10-414/714 Deep Learning Systems (needle), PyTorch internals blog posts (Edward Yang), the torch.compile and XLA docs, MLIR tutorials, Halide paper.

---

## Unit 9: Distributed Training and Scale

**Why:** No frontier model fits on one GPU; parallelism strategy is now core knowledge for any training role.

### 9.1 Communication
- Collective operations: broadcast, reduce, all-reduce, all-gather, reduce-scatter, all-to-all [D]
- Ring and tree all-reduce algorithms and their bandwidth/latency costs [D]
- NCCL, `torch.distributed`, process groups [D]
- Overlapping communication with computation [D]

### 9.2 Parallelism strategies
- Data parallelism (DDP) and gradient bucketing [D]
- ZeRO stages 1, 2, 3 and FSDP (FSDP2) [D]
- Tensor parallelism (Megatron-style column/row splits) [D]
- Sequence parallelism and context parallelism (Ring Attention, Ulysses) [D]
- Pipeline parallelism: GPipe, 1F1B, interleaved schedules, zero-bubble [D]
- Expert parallelism and all-to-all for MoE [D]
- Combining them (3D/4D/5D parallelism) and choosing a layout for a given cluster [D]
- Activation checkpointing and recomputation tradeoffs [D]
- Memory accounting: params, grads, optimizer state, activations [D]

### 9.3 Systems at scale
- Cluster topology and its effect on strategy [D]
- Fault tolerance, failure rates at thousands of GPUs, elastic training [D]
- Checkpointing at scale (async, sharded) [D]
- Low-communication and decentralized training (DiLoCo, local SGD) [N]
- FP8 and low-precision training at scale [D]
- Thinking in TPU pods: JAX sharding and the "How to Scale Your Model" framework [D]

**Signature project:** implement DDP, a ZeRO-style sharded optimizer, tensor parallelism, and a pipeline schedule from scratch; verify correctness with many CPU processes (`torch.distributed` with the gloo backend), then measure real communication costs on Kaggle's free 2x T4.

**Key resources:** Hugging Face "Ultra-Scale Playbook", Google DeepMind "How to Scale Your Model", Megatron-LM papers, ZeRO paper, PyTorch FSDP docs, Stanford CS336 parallelism lectures.

---

## Unit 10: Inference and Serving

**Why:** Inference is where most AI compute is now spent, and its cost determines what products are possible.

### 10.1 Inference fundamentals
- Prefill versus decode; compute-bound versus memory-bound phases [D]
- Latency metrics: TTFT, TPOT/ITL, throughput, goodput, SLOs [D]
- Arithmetic intensity of decode and why batching matters [D]
- Cost per million tokens from first principles [D]

### 10.2 Memory and batching
- KV cache sizing and management [D]
- PagedAttention (vLLM) and block tables [D]
- Continuous (in-flight) batching [D]
- Prefix caching and RadixAttention (SGLang) [D]
- Chunked prefill [D]
- Prefill/decode disaggregation and KV transfer [D]
- KV cache offloading, compression, and eviction [N]

### 10.3 Making models cheaper
- Quantization: symmetric/asymmetric, per-tensor/channel/group, PTQ versus QAT [D]
- Weight-only quantization (GPTQ, AWQ) and activation quantization (SmoothQuant) [D]
- FP8, FP4, and microscaling formats in inference [D]
- KV cache quantization [D]
- Knowledge distillation for smaller models [D]
- Pruning and sparsity (unstructured, 2:4 structured) [N]

### 10.4 Faster decoding
- Speculative decoding: draft models, the acceptance-rejection proof of exactness [D]
- Medusa, EAGLE, multi-token prediction heads, lookahead decoding [D]
- Parallel and tree-based verification [N]

### 10.5 Serving systems
- Serving engines: vLLM, SGLang, TensorRT-LLM, llama.cpp/GGUF, MLX [D]
- Parallelism for inference: tensor parallelism, expert parallelism, wide-EP for MoE [D]
- Structured and constrained decoding (grammars, JSON schema, XGrammar) [D]
- LoRA serving (multi-adapter batching) [N]
- Scheduling, admission control, and routing across replicas [D]
- On-device and edge inference [N]
- Benchmarking an inference server honestly [D]

### 10.6 Test-time compute
- Best-of-N, self-consistency, majority voting [D]
- Reasoning token budgets and diminishing returns [D]
- Tree search over LLM outputs [N]

**Signature project:** a mini inference engine: paged KV cache, continuous batching, prefix caching, and speculative decoding, benchmarked against a naive HF `generate` loop.

**Key resources:** vLLM and SGLang papers and code, "Efficient Memory Management for LLM Serving with PagedAttention", speculative decoding papers (Leviathan et al., Chen et al.), EAGLE papers, GPTQ/AWQ papers, the "Inference Arithmetic" style blog posts.

---

## Unit 11: Reinforcement Learning Foundations

**Why:** RL is how modern models learn to reason and act; the theory starts from Markov chains, which the user already knows well.

### 11.1 Bandits
- Multi-armed bandits, regret [D]
- Epsilon-greedy, UCB (with the regret proof), Thompson sampling [D]
- Contextual bandits and LinUCB [D]
- Adversarial bandits (EXP3) and the connection to game theory [N]

### 11.2 Markov decision processes
- MDPs, policies, returns, discounting [D]
- Value functions, Q-functions, Bellman expectation and optimality equations [D]
- Contraction mapping proof of convergence (Banach fixed point, from real analysis) [D]
- Dynamic programming: policy evaluation, policy iteration, value iteration [D]
- Linear programming formulation of MDPs [N]
- POMDPs and belief states [D]

### 11.3 Model-free prediction and control
- Monte Carlo methods [D]
- Temporal difference learning, TD(0), TD(lambda), eligibility traces [D]
- SARSA, Q-learning, expected SARSA, double Q-learning [D]
- On-policy versus off-policy, importance sampling corrections [D]

### 11.4 Function approximation
- Linear function approximation, feature design (relevant to classic Tetris agents) [D]
- The deadly triad: bootstrapping, off-policy, function approximation [D]
- Fitted Q-iteration [D]

### 11.5 Policy-based methods
- Policy gradient theorem derived [D]
- REINFORCE, baselines, variance reduction [D]
- Actor-critic methods [D]
- Natural policy gradient and the Fisher information connection [D]

### 11.6 RL theory
- Sample complexity, PAC-MDP [N]
- Exploration theory: optimism in the face of uncertainty, R-max [N]
- Convergence of policy gradient methods [N]

**Key resources:** Sutton and Barto (2nd ed.), David Silver's RL course, Stanford CS234, Agarwal et al. "RL: Theory and Algorithms".

---

## Unit 12: Deep Reinforcement Learning

**Why:** Deep RL is the toolbox behind game-playing agents, robotics, and the RL algorithms used on LLMs.

### 12.1 Value-based deep RL
- DQN: replay buffers, target networks [D]
- Double DQN, dueling networks, prioritized replay, n-step returns, distributional RL (C51, QR-DQN), noisy nets, Rainbow [D]

### 12.2 Policy optimization
- A2C/A3C [D]
- Generalized advantage estimation (GAE) [D]
- TRPO and trust regions [D]
- PPO in full detail, including the "37 implementation details" [D]
- Vectorized environments and throughput [D]

### 12.3 Continuous control
- DDPG, TD3 [D]
- Soft actor-critic and maximum entropy RL [D]

### 12.4 Model-based RL
- Dyna, learned dynamics models, model predictive control [D]
- World models (Ha and Schmidhuber), Dreamer V1-V3 [D]
- MuZero (learned model plus MCTS) [D]

### 12.5 Exploration
- Count-based exploration, curiosity (ICM), random network distillation [D]
- Go-Explore [N]

### 12.6 Offline RL and imitation
- Behavior cloning, DAgger, compounding errors [D]
- Inverse RL, GAIL [D]
- Offline RL: distribution shift, CQL, IQL [D]
- Decision Transformer and RL as sequence modeling [D]

### 12.7 Other directions
- Hierarchical RL and options [N]
- Meta-RL [N]
- Goal-conditioned RL and hindsight experience replay [N]
- Sim-to-real transfer and domain randomization [N]
- RL for robotics and vision-language-action models [N]

### 12.8 Practice
- Debugging RL: what to log, common failure modes, sanity-check environments [D]
- JAX-accelerated environments (gymnax, Brax, PufferLib) and end-to-end GPU RL [D]
- Reproducibility and seed variance in RL [D]

**Signature project:** a Tetris AI in stages: hand-tuned heuristic plus GA (warm-up from Mokubot), cross-entropy method on linear features, DQN, PPO, then search plus learned value function.

**Key resources:** Berkeley CS285 (Levine), OpenAI Spinning Up, CleanRL single-file implementations, "The 37 Implementation Details of PPO", Rainbow and Dreamer papers.

---

## Unit 13: Search, Self-Play, and Multi-Agent Learning

**Why:** AlphaGo-style search plus learning is the template for "test-time compute", and multi-agent equilibrium computation builds directly on the game theory course.

### 13.1 Search plus learning
- AlphaGo, AlphaGo Zero, AlphaZero: policy/value nets guiding MCTS [D]
- PUCT, virtual loss, parallel MCTS [D]
- Self-play training loops, replay windows, evaluation gating [D]
- MuZero and Gumbel MuZero [D]
- Expert iteration [D]

### 13.2 Imperfect-information games
- Extensive-form games and information sets [S]
- Regret matching, counterfactual regret minimization (CFR, CFR+, MCCFR) [D]
- Libratus, Pluribus, DeepStack, ReBeL [D]
- Student of Games and unified search [N]

### 13.3 Multi-agent RL
- Markov games, Nash equilibria in stochastic games [D]
- Independent learners and non-stationarity [D]
- Centralized training, decentralized execution (MADDPG, QMIX, MAPPO) [D]
- Population-based training, PSRO, league training (AlphaStar) [D]
- Emergent communication and cooperation [N]
- LLM multi-agent systems and debate as games [N]

**Signature project:** AlphaZero from scratch on Connect Four or Gomoku (comparing against the alpha-beta Mokubot), plus CFR solving Kuhn and Leduc poker.

**Key resources:** AlphaGo Zero, AlphaZero, and MuZero papers, Lanctot et al. OpenSpiel, Neller and Lanctot "An Introduction to Counterfactual Regret Minimization".

---

## Unit 14: Post-Training

**Why:** "Post-training" turns a raw text predictor into an assistant, a reasoner, or an agent; it is the fastest-moving part of the field and where RL environments plug in.

### 14.1 Supervised fine-tuning
- Instruction tuning, chat templates, special tokens, loss masking [D]
- SFT data: human-written, distilled, synthetic; quality versus quantity [D]
- Catastrophic forgetting and mixing in pretraining data [D]
- Parameter-efficient fine-tuning: LoRA derivation, QLoRA, DoRA, when LoRA underperforms [D]
- Full fine-tuning versus PEFT tradeoffs [D]

### 14.2 Preference optimization
- Reward modeling: Bradley-Terry, pairwise data collection, reward model overoptimization [D]
- RLHF with PPO: KL penalty, value heads, the InstructGPT pipeline [D]
- DPO derivation from the RLHF objective [D]
- DPO variants: IPO, KTO, SimPO, ORPO, online/iterative DPO [D]
- RLAIF and Constitutional AI [D]
- Rubric-based rewards and LLM-as-judge rewards [D]

### 14.3 Reinforcement learning with verifiable rewards and reasoning
- RLVR: training on math and code with programmatic checkers [D]
- GRPO derived and compared to PPO (no value network, group-relative advantages) [D]
- GRPO variants and fixes: Dr. GRPO, DAPO, GSPO, CISPO, and length bias issues [D]
- Reasoning models: long chain-of-thought, "aha moments", R1-Zero versus R1 [D]
- Test-time scaling and thinking budgets [D]
- Outcome versus process reward models, PRM training [D]
- Entropy collapse, exploration, and pass@k versus pass@1 tradeoffs [D]
- Does RL teach new skills or sharpen existing ones (the elicitation debate) [D]

### 14.4 Distillation and self-improvement
- Off-policy distillation (SFT on teacher traces) [D]
- On-policy distillation (per-token teacher supervision on student rollouts) [D]
- Rejection sampling fine-tuning, STaR, expert iteration for LLMs [D]
- Self-play and self-improvement loops [D]
- Model collapse from training on model outputs [N]

### 14.5 Agentic post-training
- Tool-use training and function-calling data [D]
- Multi-turn RL with environment feedback [D]
- Long-horizon credit assignment for agents [D]
- Training computer-use and coding agents [D]

### 14.6 Shaping behavior
- Safety training: refusals, over-refusal, jailbreak robustness [D]
- Character and personality training, system prompts as policy [N]
- Model merging (task arithmetic, TIES, model soups) [N]

### 14.7 RL infrastructure for LLMs
- The rollout/trainer split; inference engines inside the RL loop [D]
- Synchronous versus asynchronous RL, off-policyness, importance weighting [D]
- Weight synchronization between trainer and inference workers [D]
- Frameworks: TRL, verl, OpenRLHF, prime-rl, slime, and others [D]

**Signature project:** SFT a small open model on chat data, run DPO, then run GRPO on math with a verifier and watch reasoning length grow (TinyZero-style), then try on-policy distillation from a larger model.

**Key resources:** InstructGPT, DPO, DeepSeekMath (GRPO), DeepSeek-R1, Tulu 3 and OLMo post-training reports, Nathan Lambert's RLHF Book (free online), Thinking Machines "On-Policy Distillation" post, Hugging Face TRL docs.

---

## Unit 15: RL Environments, Verifiers, and Evaluation

**Why:** Environments and evals are now a frontier bottleneck (and an industry: HUD, Prime Intellect, Mechanize, and others); this builds directly on the user's work trial.

### 15.1 Classic environment design
- The Gym/Gymnasium API, PettingZoo for multi-agent [D]
- Observation and action space design, termination versus truncation [D]
- Determinism, seeding, and reproducibility [D]
- Vectorization and performance (batched environments, GPU environments) [D]
- Reward design and reward shaping (potential-based shaping theorem) [D]
- Procedural generation and curriculum [D]

### 15.2 LLM environments
- Anatomy of an LLM RL environment: task dataset, prompt, tools, rollout loop, verifier, reward [D]
- Single-turn versus multi-turn versus agentic environments [D]
- Verifier types: exact match, symbolic math equivalence, unit tests, execution-based, rubric plus LLM judge, preference models [D]
- Task generation and difficulty calibration (pass-rate filtering, keeping tasks in the learnable zone) [D]
- Synthetic task generation at scale, from repositories and real trajectories [D]
- Sandboxing: containers, gVisor, Firecracker microVMs, network isolation [D]
- Coding environments (SWE-style repo tasks), terminal environments, browser and computer-use environments, tool-use and API environments [D]
- Environment hubs and standards (Prime Intellect verifiers, OpenReward, and similar) [D]

### 15.3 Reward hacking
- Specification gaming taxonomy (classic RL examples through LLM examples) [D]
- LLM reward hacking: test special-casing, editing tests, exploiting judges, sycophancy, length gaming [D]
- Detecting hacking: trace auditing, held-out verifiers, monitors [D]
- Hardening verifiers and environments [D]
- Goodhart's law formalized [D]

### 15.4 Evaluation science
- Benchmark design: validity, difficulty, saturation, contamination [D]
- Statistical rigor: confidence intervals, paired comparisons, bootstrap, clustered standard errors, power [D]
- pass@k versus pass^k and reliability [D]
- LLM-as-judge: biases (position, length, self-preference) and calibration [D]
- Human evaluation and arenas (Elo/Bradley-Terry ratings, connection to the LCK predictor work) [D]
- Agent benchmarks: SWE-bench family, Terminal-Bench, OSWorld, tau-bench, METR time-horizon measurements [D]
- Eval harnesses: lm-evaluation-harness, Inspect [D]
- Capability elicitation and sandbagging [N]

**Signature project:** build a multi-turn coding or puzzle environment with a hardened verifier, train a small model on it with GRPO, then red-team it: find a reward hack, patch it, and measure the effect.

**Key resources:** Prime Intellect verifiers docs, Inspect docs, SWE-bench and Terminal-Bench papers, "Specification gaming" (DeepMind), Anthropic and METR eval write-ups, "Adding Error Bars to Evals" (Miller).

---

## Unit 16: LLM Application Engineering and RAG

**Why:** This is the most common AI job description on the market: building reliable products on top of model APIs.

### 16.1 Working with model APIs
- Messages APIs, system prompts, streaming, token accounting [D]
- Prompting techniques: few-shot, chain-of-thought, role prompting, prompt chaining [D]
- Structured outputs and JSON schemas [D]
- Prompt caching and cost/latency optimization [D]
- Batch APIs and rate limits [D]

### 16.2 Embeddings and vector search
- Embedding models: contrastive training, Matryoshka embeddings, late interaction (ColBERT) [D]
- Approximate nearest neighbor search: HNSW, IVF, product quantization, ScaNN [D]
- Vector databases and their tradeoffs [D]
- Lexical search: BM25, inverted indexes [D]

### 16.3 Retrieval-augmented generation
- The RAG pipeline: ingestion, parsing, chunking, embedding, retrieval, generation [D]
- Hybrid search and reciprocal rank fusion [D]
- Rerankers (cross-encoders) [D]
- Query rewriting, HyDE, multi-hop retrieval [D]
- GraphRAG and structured retrieval [N]
- Agentic RAG (the model decides when and what to retrieve) [D]
- Long context versus RAG tradeoffs [D]
- RAG evaluation: retrieval metrics (recall@k, MRR, nDCG), faithfulness, answer relevance [D]

### 16.4 Context engineering and memory
- Context windows as a budget; what to include and in what order [D]
- Context rot and long-context failure modes (lost in the middle) [D]
- Summarization, compaction, and memory stores for long-running systems [D]
- Fine-tuning versus RAG versus prompting decision framework [D]

### 16.5 Production concerns
- Observability and tracing for LLM apps [D]
- Guardrails and output validation [D]
- Evals-driven development for LLM products [D]
- Semantic caching [N]

**Signature project:** a RAG system over a real corpus (for example, all the course's own readings) with hybrid retrieval, reranking, and an eval suite that measures every change.

**Key resources:** Anthropic and OpenAI API docs and cookbooks, "Lost in the Middle", ColBERT and HNSW papers, Hamel Husain's writing on LLM evals.

---

## Unit 17: Agents, Tool Use, and MCP

**Why:** Agentic coding and computer use are the headline capabilities of current frontier models (GPT-6 Astra's main selling points are computer use and agentic coding); building and understanding agent harnesses is a core skill.

### 17.1 Agent fundamentals
- The agent loop: observe, think, act; ReAct [D]
- Tool and function calling: schemas, parallel tool calls, error handling [D]
- Planning, reflection, and self-critique patterns [D]
- Workflows versus agents (when not to build an agent) [D]
- Multi-agent orchestration: orchestrator-worker, subagents, handoffs [D]

### 17.2 Model Context Protocol (MCP)
- Why MCP exists (N x M integration problem) [D]
- Architecture: hosts, clients, servers; JSON-RPC [D]
- Primitives: tools, resources, prompts; sampling and elicitation [D]
- Transports: stdio, Streamable HTTP; the stateless 2026-07-28 spec revision [D]
- Authorization: OAuth 2.1 resource servers [D]
- Building MCP servers and clients from scratch [D]
- MCP security: tool poisoning, confused deputy, token passthrough [D]
- Related protocols: Agent Skills, agent-to-agent (A2A) protocols [D]

### 17.3 Agent frameworks and SDKs
- Claude Agent SDK, OpenAI Agents SDK, LangGraph [D]
- DSPy and programmatic prompt optimization [N]
- Building without a framework (and why many teams do) [D]

### 17.4 Coding agents
- How harnesses like Claude Code and Codex work: tool design, file editing strategies, context compaction, subagents, permissions, sandboxing [D]
- Repository understanding: search tools, code maps, LSP integration [D]
- Test-driven agent loops and verification [D]
- Using coding agents effectively as an engineer (agentic coding workflows) [D]

### 17.5 Computer-use and browser agents
- Screenshot-based versus accessibility-tree-based control [D]
- Visual grounding and coordinate prediction [D]
- Browser automation stacks [D]
- Benchmarks: OSWorld, WebArena, and successors [D]

### 17.6 Long-horizon agents
- Memory architectures (episodic, semantic, scratchpads, files as memory) [D]
- Deep research agents [D]
- Task horizon measurement (METR) and reliability compounding [D]

### 17.7 Agent security
- Prompt injection (direct and indirect) [D]
- The "lethal trifecta": private data, untrusted content, external communication [D]
- Sandboxing, least privilege, human-in-the-loop design [D]

**Signature project:** a mini coding agent from scratch (no framework) with file tools, a shell sandbox, context compaction, and MCP client support; plus an MCP server for a real data source; evaluated on a small SWE-style task set.

**Key resources:** Anthropic "Building Effective Agents", MCP specification, ReAct and Toolformer papers, SWE-agent paper, Simon Willison's writing on prompt injection.

---

## Unit 18: Generative Models and Multimodality

**Why:** Image, video, audio, and world models use different math (diffusion, flows) that shows up across the field, including in robotics and diffusion language models.

### 18.1 Latent variable models
- Variational autoencoders: ELBO derivation, reparameterization trick [D]
- VQ-VAE and discrete latents (the basis of many tokenizers) [D]
- Normalizing flows [D]
- GANs: minimax formulation, mode collapse, Wasserstein GAN, StyleGAN [D]

### 18.2 Diffusion and flow models
- DDPM derived [D]
- Score matching and the SDE view (requires a short stochastic calculus primer) [D]
- DDIM and fast samplers [D]
- Classifier and classifier-free guidance [D]
- Latent diffusion (Stable Diffusion), Diffusion Transformers (DiT) [D]
- Flow matching and rectified flow [D]
- Consistency models and distillation for few-step sampling [N]
- Video generation [N]

### 18.3 Vision and multimodal representation
- Vision Transformers (ViT), patching [D]
- Self-supervised vision: SimCLR, MAE, DINO/DINOv2, JEPA [D]
- CLIP and SigLIP contrastive image-text models [D]
- Vision-language models: encoder plus projector (LLaVA-style) versus native multimodal [D]
- Autoregressive image generation and unified multimodal models [N]

### 18.4 Audio and speech
- Spectrograms, audio tokenizers and neural codecs [D]
- ASR (Whisper), TTS, speech-to-speech and full-duplex voice models [N]

### 18.5 World models and embodiment
- Generative world models and interactive environments (Genie-style) [D]
- Vision-language-action models for robotics [N]

**Signature project:** a small diffusion model and a flow-matching model trained on a simple image dataset, plus a tiny CLIP.

**Key resources:** Lilian Weng's posts on diffusion, "Understanding Diffusion Models: A Unified Perspective" (Luo), Song et al. score-based SDE paper, Lipman et al. flow matching paper, Stanford CS236.

---

## Unit 19: Interpretability

**Why:** Mechanistic interpretability is a major research area at frontier labs and a natural fit for a math background.

### 19.1 Foundations
- Probing classifiers and their limits [D]
- Attribution methods: saliency, integrated gradients [D]
- The residual stream and the logit lens, tuned lens [D]

### 19.2 Mechanistic interpretability
- Circuits: induction heads, indirect object identification [D]
- Activation patching, path patching, causal scrubbing [D]
- Superposition and toy models of superposition [D]
- Sparse autoencoders, transcoders, crosscoders [D]
- Attribution graphs and circuit tracing [D]
- Feature steering and steering vectors, representation engineering [D]
- Linear representation hypothesis [D]

### 19.3 Applied interpretability
- Chain-of-thought faithfulness and monitorability [D]
- Interpretability for auditing models (finding hidden objectives) [N]
- Tooling: TransformerLens, nnsight, SAELens [D]

**Signature project:** find and verify an induction-head circuit in a small model, then train a sparse autoencoder on its activations and steer behavior with a discovered feature.

**Key resources:** Anthropic Transformer Circuits thread, Neel Nanda's guides and ARENA curriculum, "Toy Models of Superposition", "Towards Monosemanticity", "Scaling Monosemanticity", attribution graph papers.

---

## Unit 20: Alignment, Safety, and Security

**Why:** Every frontier lab has large safety teams, and safety debates shape releases (Astra's hard-to-monitor reasoning is a live example).

### 20.1 Alignment concepts
- Outer versus inner alignment, mesa-optimization [D]
- Specification gaming and goal misgeneralization [D]
- Sycophancy, deception, sandbagging, alignment faking, scheming evaluations [D]
- Situational awareness and evaluation awareness [D]

### 20.2 Techniques
- Scalable oversight: debate, recursive reward modeling, weak-to-strong generalization [D]
- AI control: monitoring untrusted models, trusted editing [D]
- Chain-of-thought monitoring and its fragility under optimization pressure [D]
- Unlearning [N]

### 20.3 Security and robustness
- Adversarial examples and robustness (FGSM, PGD) [D]
- Jailbreaks and red-teaming methods (manual and automated, GCG) [D]
- Data poisoning and backdoors (sleeper agents) [D]
- Model extraction and membership inference [N]
- Differential privacy (DP-SGD) and memorization [N]
- Watermarking generated content [N]

### 20.4 Governance
- Responsible scaling policies, frontier safety frameworks, preparedness frameworks [D]
- Dangerous capability evaluations (cyber, bio, autonomy, self-improvement) [D]
- Regulation landscape (EU AI Act, US state laws) [N]

**Key resources:** "Concrete Problems in AI Safety", Anthropic, OpenAI, and DeepMind safety papers, AI Safety Fundamentals curriculum, "AI Control" (Greenblatt et al.), Sleeper Agents paper.

---

## Unit 21: Other Domains of Deep Learning

**Why:** Breadth: industry hires for recommendation, forecasting, and science roles, and AI for math is a natural target for a math double major.

### 21.1 Graph neural networks
- Message passing, GCN, GAT, GraphSAGE [D]
- Over-smoothing and expressivity (Weisfeiler-Lehman) [N]

### 21.2 Recommender systems
- Collaborative filtering, matrix factorization [D]
- Two-tower retrieval and ranking models, DLRM [D]
- Generative recommenders [N]

### 21.3 Time series
- Classical forecasting (ARIMA, exponential smoothing) [D]
- Deep forecasting and time-series foundation models [N]

### 21.4 AI for science
- AlphaFold and protein structure prediction [N]
- Neural operators and physics-informed networks [N]
- Weather models (GraphCast-style) [N]

### 21.5 AI for mathematics and formal reasoning
- Lean 4 and interactive theorem proving [D]
- LLM theorem provers, autoformalization, AlphaProof-style RL with a proof checker as verifier [D]
- Competition math as a benchmark and its limits [D]

### 21.6 Tabular deep learning
- When deep learning beats gradient boosting on tables and when it does not [N]

---

## Unit 22: MLOps and Production ML Systems

**Why:** Shipping and operating models is most of the job at most companies.

### 22.1 Pipelines and reproducibility
- Data versioning, feature pipelines, dataset cards [D]
- Experiment tracking and model registries [D]
- Containerizing ML (Docker with CUDA, image size discipline) [D]

### 22.2 Infrastructure
- Kubernetes for ML, GPU scheduling, Slurm for training clusters [D]
- Ray for distributed Python [D]
- Object storage, data lakes, and high-throughput data loading [D]
- GPU cloud economics and capacity planning [D]

### 22.3 Operating models
- Model monitoring, drift detection, online evaluation [D]
- A/B testing and interleaving for ML [D]
- CI/CD for models and evals as regression tests [D]
- Incident response for ML systems [N]

---

## Capstone projects (cross-unit)

These integrate many units and double as portfolio pieces:

1. **MiniGPT end to end:** tokenizer, pretraining, SFT, preference tuning, RL on verifiable tasks, evaluation, and serving through the custom inference engine (Units 5, 6, 10, 14, 15).
2. **Falling-block puzzle AI:** a fast Tetris-style environment (standard guideline mechanics, implemented from scratch, no trademarked branding or assets) with a lineage of agents from heuristic search to deep RL to AlphaZero-style search (Units 2, 11, 12, 13, 15).
3. **RL environment plus training run:** a hardened multi-turn agentic environment, a GRPO training run on it, and a reward-hacking audit (Units 14, 15, 17).
4. **Performance engineering:** FlashAttention-style kernels plus a mini tensor compiler, plugged into the MiniGPT (Units 7, 8).
5. **Coding agent:** a from-scratch agent harness with MCP support, evaluated on a self-built task suite (Units 16, 17, 15).
