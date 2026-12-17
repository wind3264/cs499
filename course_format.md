# CS499: Course Format

This document decides how the course is delivered.
`topics.md` decides what is taught.

## Design goals

1. Very deep understanding, including niche material when it is useful.
2. Learn by doing: every lesson has hands-on coding and problem solving.
3. Socratic tutoring after each lesson, using the `socratic-tutor` skill.
4. No grades, no exams, no deadlines.
5. Huge breadth, self-paced.
6. Job-market relevance: the end state is someone who can work as a research engineer, ML engineer, inference/kernel engineer, or RL environment engineer.
7. **Costs $0.**
   Every lesson, lab, and resource must be completable for free.
8. Shareable: friends can take the course too, each tracking their own progress.

## Decision 1: Delivery medium

### Options considered

| Option | Strengths | Weaknesses |
|---|---|---|
| **Static website (Astro + Starlight, MDX)** | Clean reading experience; KaTeX math, syntax-highlighted code, full-text search, sidebar navigation across ~200 lessons; interactive widgets as embedded components; content is plain MDX in git, so agents can write and revise it; free hosting | Small one-time setup cost |
| LaTeX compiled to PDF | Best math typesetting | Poor for code-heavy material; no interactivity; no cross-lesson search or linking; awkward to share and update |
| Jupyter Book / MyST notebooks | Executable code inside the notes | Interactive JS widgets are awkward; slow builds; long-form reading in notebooks is worse; notebooks diff badly in git |
| Plain Markdown on GitHub | Zero infrastructure | Weak math rendering, no interactivity, no search, no course-like structure |
| Original video lectures | Good for intuition and pacing | Cannot be produced at the needed quality here; slow to consume; hard to search or revise; goes stale quickly |
| Hosted docs (Notion and similar) | Nothing to build | Content is split from the code labs and not version-controlled with them |

### Decision

**A website (static lesson pages on Vercel) is the only medium. Lectures are written text.**

- Framework: Astro with the Starlight docs theme, lessons as MDX, KaTeX for math (`remark-math` + `rehype-katex`), Expressive Code for code blocks, Pagefind search (built into Starlight), and React islands for interactive widgets.
- Hosting: Vercel, with static lesson pages and a small serverless progress API (see Decision 7).
  Authors preview locally with `npm run dev`.
- Text beats video here because it can be denser and more precise, is searchable, can be revised whenever the field moves, and is faster to read than video is to watch.
- No PDF versions of lessons.

## Decision 2: Writing style

Lessons are written for a human university CS/math student, not in compressed expert shorthand.

- Plain, direct sentences.
  One idea per sentence, short paragraphs.
- Define every term the first time it appears, and never stack undefined jargon.
- Order within a topic: motivation (what problem are we solving), intuition, a small concrete example with actual numbers, then the formal version, then code.
- Show the steps.
  A derivation that skips the step a reader would get stuck on is not finished.
- Use worked examples and pictures generously.
- No filler, no hype, no vague metaphors, no hedging walls, no "it's important to note that".
- Do not dumb it down: keep full rigor, real math, and real code.
  The reader has taken real analysis, linear algebra, probability, algorithms, and systems courses, so those can be used freely (with a short reminder when a result is non-obvious).
- Test for every section: could a strong CS junior who has never seen this topic follow it on a first careful read?

## Decision 3: Course structure

- **Units** (23, numbered 0-22, from `topics.md`) group related concepts.
- **Lessons** are the atomic unit: one coherent topic, roughly 6-12 hours of total work, about 170-200 lessons in all.
- **Unit capstones** close out major units, and five cross-unit capstones (listed at the end of `topics.md`) double as portfolio projects.
- Rough total: 1,400-1,900 hours.
  At ~40 hours/week, that is 9-12 months.

### Path through the units

The default path gets to a working mini GPT early for motivation, then runs two parallel tracks.
Each step only depends on steps before it.

1. **Foundations:** Unit 0, the core of Unit 1 (1.2 matrix calculus, 1.3 probability and statistics, 1.4 information theory, 1.5 optimization basics, 1.6 numerics), Unit 3 (compressed, since much of it is [S]/[R]), then Unit 4.
   The rest of Unit 1 is taught just-in-time: later lessons link to the specific math lesson they need (for example, MCMC and SDE basics right before diffusion in Unit 18).
2. **First LLM:** Unit 5 (transformers, ending in a from-scratch GPT) and the small-scale parts of Unit 6.
3. **Two parallel tracks**, alternating (for example, a week on each):
   - Systems track, bottom-up: Unit 7 (GPU hardware and kernels), Unit 8 (compilers and framework internals, which needs Triton from Unit 7), Unit 9 (distributed training), Unit 10 (inference, whose parallelism section needs Unit 9), then the large-scale parts of Unit 6 (which need Unit 9).
   - RL track: Unit 2 (short), Unit 11, then section 15.1 (classic environment design), then Unit 12 (where the falling-block puzzle environment is built and the agent lineage starts), then Unit 13.
4. **Modern LLM stack**, in this order:
   - Unit 16 (APIs, embeddings, RAG).
   - Unit 17 (agents, tool use, MCP, sandboxing).
   - Unit 14 (post-training; its agentic and multi-turn parts need Unit 17, and its RL infrastructure needs Unit 10).
   - The rest of Unit 15 (LLM environments, verifiers, reward hacking, evals; needs Units 14 and 17).
5. **Breadth:** Units 18-22, in whatever order interest dictates.
   Unit 19 (interpretability) only needs Unit 5, so it can be pulled earlier as a side track.

Each lesson lists hard prerequisites (needed) and soft prerequisites (helpful), and the site shows the prerequisite graph, so jumping ahead is always possible.

## Decision 4: Anatomy of a lesson

Every lesson page follows the same template:

1. **Header:** lesson ID (for example `05.03`), title, estimated hours, hard and soft prerequisites, a "why this matters" paragraph, and a **buzzword decoder** listing the jargon this lesson explains in plain terms.
2. **Lecture notes:** the main content, following Decision 2.
   Typically 5,000-15,000 words, as long as the topic needs.
   Every key claim cites a primary source.
   Interactive widgets appear where they help intuition.
3. **Readings:** primary papers and docs, marked required or optional, each with a sentence on what to get out of it.
4. **Tutor checkpoint:** see Decision 6.
5. **Problem set:** see Decision 5.
6. **Lab:** see Decision 5.
7. **Rabbit holes:** [N] material and pointers for going further, clearly marked optional.
8. **External resources:** a closing list of the best resources on the topic elsewhere: videos (3Blue1Brown, Karpathy, university lecture recordings like CS336, CS285, and CS231n, GPU MODE), free online courses, blog posts, and interactive explainers.
   **Every external resource must be free**: no paywalled books, courses, or articles.
   Each entry says what it is good for.

The order in which a learner works through it is **read, then tutor, then problems, then lab**.

## Decision 5: Hands-on work

### Problem sets

Each lesson has 5-15 problems, mixing these types:

- **Derivations and proofs:** derive backprop through LayerNorm, prove Bellman operator contraction, derive the DPO loss, prove speculative decoding is exact.
- **Back-of-the-envelope estimates:** KV cache memory for a given model and context, FLOPs and time to train a model, the roofline-bound speed of a kernel, cost per million tokens.
- **Predict the output:** what does this code print, what does this loss curve look like.
- **Diagnose:** a training curve, profiler trace, or reward curve showing a failure; explain the cause.
- **Paper questions:** questions that require reading the assigned paper closely.
- **Design questions:** open-ended system design ("design the serving stack for...").

Solutions are on a separate page, linked after the problems.
Learners write answers in their workspace (Markdown or LaTeX) and can ask Claude to "review my problem set for <lesson-id>" for detailed feedback, with no score.

### Labs

Labs are real code in a Python workspace managed by `uv` (with C++/CUDA where the unit needs it).

- Each lab is a directory `labs/<lesson-id>-<slug>/` with:
  - `README.md`: the spec, background, and stretch goals.
  - Skeleton code with clearly marked `TODO`s that raise `NotImplementedError`.
  - `tests/`: pytest tests that act as the spec, so correctness is self-checkable.
  - `bench/` for performance labs: benchmark scripts with a target.
- Reference solutions live in the repo under `solutions/`, on the honor system.
- From scratch first, then the real tool: implement attention yourself, then use `F.scaled_dot_product_attention`; write PPO yourself, then read CleanRL's.
- Labs build on each other where possible (the autograd engine from Unit 4 is reused; the GPT from Unit 5 becomes the subject of Units 6, 10, 14, and 19).

### Compute: $0, hard constraint

No lab may require paid compute.
The local machine has no NVIDIA GPU (Intel Iris Xe, 16 GB RAM), so labs are designed around free resources:

| Work | Free resource |
|---|---|
| Most of Units 0-5, 11-13, 16-17, and small versions of everything | Laptop CPU |
| Kernel correctness while developing Triton kernels | Triton's CPU interpreter (`TRITON_INTERPRET=1`) under WSL2 |
| CUDA C++, profiling, benchmarks, small to medium training runs | Free notebook GPUs: Google Colab (T4) and Kaggle (about 30 GPU-hours/week, 2x T4) |
| Distributed training algorithms (Unit 9) | Many CPU processes with `torch.distributed` and the gloo backend for correctness, then Kaggle's 2x T4 for real NCCL communication |
| JAX and TPU sharding | Kaggle's free TPU quota (about 20 hours/week) |
| Hopper/Blackwell-only features (TMA, wgmma, FP8/FP4 tensor cores) | Modal's free monthly credits if still available; otherwise taught through reading, provided profiler traces, and exercises that do not need the hardware |
| Larger LLM post-training (Unit 14) | Small open models (0.5B-1.5B) with LoRA on a free T4 |

Free-tier quotas change often, so each lab states its expected free-tier usage, and long runs are designed to checkpoint and resume across the session limits of free notebooks (12 hours on Kaggle, less on Colab).
If the learner has access to university compute (for example, through a research lab), labs can use it, but no lab assumes it.

## Decision 6: Socratic tutor integration

The `socratic-tutor` skill starts only when a message contains the exact phrase "tutor me", builds a skill map of 4-10 subskills, runs a diagnostic, and then teaches by questioning.
It supports "save state" and "resume from:".
The course plugs into it like this:

1. **Every lesson defines its subskills in advance** in its frontmatter, so every tutoring session on that lesson uses a consistent skill map that matches the notes.
2. **Every lesson has a ready-made tutor prompt** with a copy button, for example:
   `tutor me on CS499 lesson 05.03 (Scaled dot-product attention). Read site/src/content/docs/units/05-transformers/03-attention.mdx and use its tutor subskills as the skill map. Target level 4/5.`
   Running it from Claude Code inside a clone of the repo lets the tutor read the lesson and the learner's own lab code.
3. **State is saved in the learner's workspace:** at the end of a session, "save state" also writes the block to `workspace/tutor/<lesson-id>.md`.
4. **Spaced review is built in.**
   Each unit ends with a review lesson whose prompt tells the tutor to load all saved states for the unit and focus on the weakest subskills.
   A standing "mixed review" prompt pulls subskills from all completed units.
5. **Misconceptions feed back into the course**: when the same misconception keeps appearing, the authoring agent revises the lesson.
6. **No grades.**
   Skill-map levels are feedback, not grades, and the skill's final mixed assessment is optional.

Friends taking the course need their own Claude access and the `socratic-tutor` skill installed; everything else works without it.

## Decision 7: Hosting, sharing, and per-learner progress

- **Repository:** a public GitHub repo.
  The transcript (and any other personal files) is gitignored, and no secrets are ever committed (they live in Vercel environment variables).
  Friends clone it directly to do the labs; no invites needed.
  No license for now (revisit if other people start using the course).
- **Hosting:** Vercel (free Hobby plan), deploying automatically on every push, with a preview deployment for each branch so new lessons can be checked before they go live.
  Lesson pages are prerendered static HTML (fast, no server cost); only the progress API runs as serverless functions (Astro's Vercel adapter).
  GitHub Pages was rejected because it cannot run any server code.
- **Per-learner progress on the site:**
  - Works signed out: completion checkboxes and a progress dashboard stored in the browser's `localStorage`.
  - Optional "Sign in with GitHub": progress is then saved to a small free-tier Postgres database and synced across devices, so clearing browser data loses nothing.
    On sign-in, local progress is merged into the account.
  - Export/import to a JSON file as a fallback.
  - The database stores only a GitHub user ID, username, and which items are complete.
- **Per-learner work on disk:** each clone has a gitignored `workspace/` directory holding the learner's lab work, problem-set answers, saved tutor states, and a `profile.md` describing their background (so Claude calibrates tutoring to them).
  Because it is gitignored, `git pull` brings in new course content without conflicting with a learner's own work.
  A small `uv run cs499 start <lesson-id>` command copies a lab's skeleton into the workspace.
  The site and the CLI tell learners to back up `workspace/` (for example, as its own private git repo), since deleting the folder deletes their work.

## Decision 8: How the course gets built and maintained

Stable foundational units (0-5, plus 2, 3, 11, 12, 13, which change slowly) can be written as far ahead as time allows.
Fast-moving units (6, 9, 10, 14, 15, 16, 17, 20) are written just in time, about one unit ahead of the learner, so they stay current in a field that moves monthly.

- **Calibrate from evidence:** before writing a unit, read the owner's saved tutor states and recent work to adjust depth.
- **Freshness checks:** fast-moving units (6, 9, 10, 14, 15, 16, 17, 20) are re-researched with web search at authoring time, and each lesson shows an "accurate as of" date.
- **Quality bar for each lesson** (an agent must not mark a lesson done until all of these hold):
  - The site builds with no errors, and math and widgets render correctly (checked in a browser).
  - Every lab's tests pass on the reference solution and fail on the skeleton.
  - Every lab runs on free resources within the stated free-tier usage.
  - Every derivation has been checked step by step, and numerical claims have been checked by running code where possible.
  - Every citation points to a real source that says what the lesson claims it says.
  - Every external resource is free and the link works.
  - The writing follows Decision 2.
  - The problem set has complete solutions.
  - The tutor subskills and tutor prompt are present.

## Repository layout

```
499/
  CLAUDE.md              # living state of the repo, for agents
  topics.md              # master topic list (the "what")
  course_format.md       # this file (the "how")
  .gitignore             # excludes the transcript, workspace/, build output
  site/                  # Astro + Starlight website
    src/content/docs/units/<NN-slug>/<MM-slug>.mdx
    src/content/docs/units/<NN-slug>/<MM-slug>-solutions.mdx
    src/components/      # interactive widgets, progress tracking
  labs/                  # uv workspace; one directory per lab (skeletons + tests)
  solutions/             # reference solutions for labs
  workspace/             # gitignored; each learner's own work, tutor states, profile
```
