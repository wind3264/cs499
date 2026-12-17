// Single source of truth for unit numbering, titles, and content directories.
// The sidebar shows a unit only once its directory exists.
export const units = [
	{ n: 0, dir: '00-orientation', title: 'Orientation and Toolchain' },
	{ n: 1, dir: '01-math', title: 'Mathematics for Machine Learning' },
	{ n: 2, dir: '02-classical-ai', title: 'Classical AI: Search, Planning, and Reasoning' },
	{ n: 3, dir: '03-classical-ml', title: 'Classical Machine Learning' },
	{ n: 4, dir: '04-deep-learning', title: 'Deep Learning Foundations' },
	{ n: 5, dir: '05-transformers', title: 'Transformers and Modern Architectures' },
	{ n: 6, dir: '06-pretraining', title: 'Pretraining' },
	{ n: 7, dir: '07-gpu', title: 'GPU Architecture and Kernel Programming' },
	{ n: 8, dir: '08-compilers', title: 'Compilers, ML Compilers, and Framework Internals' },
	{ n: 9, dir: '09-distributed', title: 'Distributed Training and Scale' },
	{ n: 10, dir: '10-inference', title: 'Inference and Serving' },
	{ n: 11, dir: '11-rl-foundations', title: 'Reinforcement Learning Foundations' },
	{ n: 12, dir: '12-deep-rl', title: 'Deep Reinforcement Learning' },
	{ n: 13, dir: '13-search-self-play', title: 'Search, Self-Play, and Multi-Agent Learning' },
	{ n: 14, dir: '14-post-training', title: 'Post-Training' },
	{ n: 15, dir: '15-environments-evals', title: 'RL Environments, Verifiers, and Evaluation' },
	{ n: 16, dir: '16-llm-apps', title: 'LLM Application Engineering and RAG' },
	{ n: 17, dir: '17-agents', title: 'Agents, Tool Use, and MCP' },
	{ n: 18, dir: '18-generative', title: 'Generative Models and Multimodality' },
	{ n: 19, dir: '19-interpretability', title: 'Interpretability' },
	{ n: 20, dir: '20-safety', title: 'Alignment, Safety, and Security' },
	{ n: 21, dir: '21-other-domains', title: 'Other Domains of Deep Learning' },
	{ n: 22, dir: '22-mlops', title: 'MLOps and Production ML Systems' },
];

export const STEPS = ['read', 'tutor', 'problems', 'lab'];
