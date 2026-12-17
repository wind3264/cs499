// Single source of truth for unit numbering, titles, and content directories.
// The sidebar shows a unit only once its directory exists.
export const units = [
	{ n: 0, dir: '00-orientation', title: 'Orientation and Toolchain', short: 'Orientation' },
	{ n: 1, dir: '01-math', title: 'Mathematics for Machine Learning', short: 'Math for ML' },
	{ n: 2, dir: '02-classical-ai', title: 'Classical AI: Search, Planning, and Reasoning', short: 'Classical AI' },
	{ n: 3, dir: '03-classical-ml', title: 'Classical Machine Learning', short: 'Classical ML' },
	{ n: 4, dir: '04-deep-learning', title: 'Deep Learning Foundations', short: 'Deep learning' },
	{ n: 5, dir: '05-transformers', title: 'Transformers and Modern Architectures', short: 'Transformers' },
	{ n: 6, dir: '06-pretraining', title: 'Pretraining', short: 'Pretraining' },
	{ n: 7, dir: '07-gpu', title: 'GPU Architecture and Kernel Programming', short: 'GPUs and kernels' },
	{ n: 8, dir: '08-compilers', title: 'Compilers, ML Compilers, and Framework Internals', short: 'Compilers' },
	{ n: 9, dir: '09-distributed', title: 'Distributed Training and Scale', short: 'Distributed training' },
	{ n: 10, dir: '10-inference', title: 'Inference and Serving', short: 'Inference' },
	{ n: 11, dir: '11-rl-foundations', title: 'Reinforcement Learning Foundations', short: 'RL foundations' },
	{ n: 12, dir: '12-deep-rl', title: 'Deep Reinforcement Learning', short: 'Deep RL' },
	{ n: 13, dir: '13-search-self-play', title: 'Search, Self-Play, and Multi-Agent Learning', short: 'Search and self-play' },
	{ n: 14, dir: '14-post-training', title: 'Post-Training', short: 'Post-training' },
	{ n: 15, dir: '15-environments-evals', title: 'RL Environments, Verifiers, and Evaluation', short: 'Environments and evals' },
	{ n: 16, dir: '16-llm-apps', title: 'LLM Application Engineering and RAG', short: 'LLM apps and RAG' },
	{ n: 17, dir: '17-agents', title: 'Agents, Tool Use, and MCP', short: 'Agents and MCP' },
	{ n: 18, dir: '18-generative', title: 'Generative Models and Multimodality', short: 'Generative models' },
	{ n: 19, dir: '19-interpretability', title: 'Interpretability', short: 'Interpretability' },
	{ n: 20, dir: '20-safety', title: 'Alignment, Safety, and Security', short: 'Alignment and safety' },
	{ n: 21, dir: '21-other-domains', title: 'Other Domains of Deep Learning', short: 'Other domains' },
	{ n: 22, dir: '22-mlops', title: 'MLOps and Production ML Systems', short: 'MLOps' },
];

// Groups for the units menu, by topic.
export const parts = [
	{ title: 'Foundations', units: [0, 1, 2, 3, 4] },
	{ title: 'Language models', units: [5, 6] },
	{ title: 'Systems', units: [7, 8, 9, 10] },
	{ title: 'Reinforcement learning', units: [11, 12, 13] },
	{ title: 'The LLM stack', units: [14, 15, 16, 17] },
	{ title: 'Breadth', units: [18, 19, 20, 21, 22] },
];

export const STEPS = ['read', 'tutor', 'problems', 'lab'];
