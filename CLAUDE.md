# CLAUDE.md

This file is the living state of the CS499 repo.
Read it at the start of every session, and update it before ending any session that changes the repo.

## Maintaining this file

- Keep only what is currently true and relevant.
  When something changes, rewrite the affected section instead of appending a new note.
- Delete anything obsolete or redundant: finished tasks, answered questions, superseded decisions, stale status.
- Do not keep a changelog or session history here; git history covers that.
- Do not duplicate content that lives in `topics.md` or `course_format.md`; point to it.

## What this repo is

"CS499: Advanced AI LARPing" is a self-paced virtual course, built for the repo owner (a junior math and CS double major) and shared with friends.
Goal: very deep and broad mastery of modern AI, from math and classical ML through transformers, pretraining, post-training, RL and RL environments, GPU kernels, ML compilers, distributed training, inference, agents/MCP/RAG, and safety.
There are no grades, exams, or deadlines, and none should ever be added.

## Key files

- `topics.md` - master topic list in 23 units (0-22) with depth tags ([S] skim, [R] refresh, [D] deep, [N] niche) calibrated to the owner's background, plus cross-unit capstones.
- `course_format.md` - all delivery decisions: website, writing style, unit order, lesson template, problem sets, labs, $0 compute plan, socratic-tutor integration, hosting and progress tracking, authoring quality bar, repo layout.
- `.gitignore` - excludes the owner's transcript PDF and every learner's `workspace/`.
  The transcript is private: never commit it, quote it in course content, or send its contents to external services.

## Current state

- Phase: building content (owner said on 2026-12-17 to keep building indefinitely until told to stop).
- Published lessons: all of Units 0 (00.01-00.06), 1 (01.01-01.11), 2 (02.01-02.06), and 3 (03.01-03.07), plus 04.01-04.07. Next: 04.08 (representation learning: word2vec, autoencoders, contrastive learning; Unit 4 labs from 04.02 on use PyTorch on CPU with generated data, and recurrent-model tests call `torch.set_num_threads(1)` for speed).

## Infrastructure

- GitHub: https://github.com/wind3264/cs499 (public, branch `main`); `gh` is logged in as the owner.
- Site: Astro 7 + Starlight 0.43 in `site/`, live at https://cs499.vercel.app via Vercel project `akim-a362/cs499` (root `site`); pushes to `main` deploy automatically.
  The Vercel CLI is logged in; use `npx vercel`.
- Database: Neon Postgres attached to the Vercel project (`DATABASE_URL`); `npm run db:migrate` (from `site/`) creates the Better Auth tables and our `progress` table.
  Neon also injected unused `AWS_*` and `NEON_AI_GATEWAY_*` variables; ignore them.
- Auth: Better Auth with GitHub sign-in (`site/src/lib/auth*.`, `site/src/pages/api/auth/[...all].ts`); progress sync API at `site/src/pages/api/progress.ts`.
- Progress: one JSON document per learner (format and merge rules in `site/src/lib/progress-merge.mjs`: lesson steps, last-viewed lessons with section, studied lessons per day), kept in localStorage and merged into the `progress` table when signed in.
  It drives the header units menu (`UnitsMenu.astro`), the continue card on the home page, and `/dashboard/` (heatmap and statistics); `npm test` in `site/` tests the merge and course logic.
  The site is verified signed in end to end, including cross-device sync.
  One GitHub OAuth app with redirect URIs for `https://cs499.vercel.app` and `http://localhost:4321`.
  Env vars: `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`, `BETTER_AUTH_SECRET`, `BETTER_AUTH_URL`, `DATABASE_URL` (declared in `astro.config.mjs` `env.schema`).
- Local dev env: `npx vercel env pull site/.env.local --environment=development --yes` (gitignored).
  Never print, commit, or paste secret values.
- Python: `uv` at `~/.local/bin`; root `pyproject.toml` (CPU-only torch), `uv run cs499 list|start|verify`.

## Authoring conventions

- Units are listed in `site/src/data/units.mjs`; a unit appears in the sidebar once `site/src/content/docs/units/<dir>/` exists.
- A unit's `index.mdx` lists its planned lessons with numbers; published lessons already cross-reference planned ones (for example 01.07 covers the edge of stability, 01.08 covers Muon), so keep the numbering or update those references.
- Each unit has `index.mdx` (overview, `sidebar.order: 0`, label "Overview"); update its lesson list when publishing a lesson.
- Lesson: `units/<dir>/<NN>-<slug>.mdx` with `sidebar.label: "UU.LL Title"` and the `lesson:` frontmatter (id, hours, accurateAsOf, subskills 4-10, optional prereqs/steps); schema in `site/src/content.config.ts`.
  Body sections in order: Why this matters (with buzzword decoder), numbered content sections, Summary, Readings, `## Tutor checkpoint` + `<TutorCheckpoint />`, Problem set, Lab (`<Lab dir=... compute=... hours=... />`), Rabbit holes, External resources (free only).
- Solutions: `units/<dir>/<NN>-<slug>-solutions.mdx` with `sidebar.hidden: true`.
- Labs: `labs/<id>-<slug>/` (README.md, conftest.py that adds the lab dir to `sys.path`, skeleton modules with TODOs raising `NotImplementedError`, `tests/`); reference solution files in `solutions/<id>-<slug>/`.
  `uv run cs499 verify <id>` must print `ok` (tests fail on skeleton, pass on solution).
- Before publishing: `npm run build` in `site/` with no errors, check pages in a browser (dev server: `npx astro dev --background`), check external links return 200.
- Astro 7 gotchas: math needs `markdown.processor: unified({...})` from `@astrojs/markdown-remark`; Starlight sidebar groups need `items: [{ autogenerate }]`; in `.astro` components put inline `<code>` on the same line as surrounding text or use `{' '}` to keep spaces.
  Keep the top-level `katex` package on the same version as the one `rehype-katex` bundles (`npm ls katex`), or the CSS class names drift and subscripts render full-size.
  The dev server can serve stale content after new pages are added; restart it (`npx astro dev stop`, then `--background`).

## Learner profile (owner)

Full calibration is at the top of `topics.md`.
Strong: proof-based math (analysis, algebra, topology), linear algebra, vector calculus, ODEs, probability, Markov chains, algorithms, game theory.
Gaps: statistics, optimization, information theory, numerical methods, compilers, networking, GPUs, any formal ML.
Systems (architecture, OS) is covered but less solid, so re-derive systems prerequisites instead of assuming them.
Has built alpha-beta game engines with a GA, LightGBM models, C/OpenMP search code, Next.js apps, and RL environments in a work trial.
Compute budget is $0, and lab or university compute (including TACC) is off-limits for this course.
No GitHub Student Developer Pack.

## Rules for agents working here

- **Write for humans.**
  Lessons must be readable by a university CS student on a first careful read: plain direct sentences, every term defined before use, intuition and a concrete example before formalism, all derivation steps shown.
  No compressed expert shorthand, jargon stacking, filler, or hype.
  Do not dumb it down either: keep full rigor, real math, and real code.
  Full rules are in `course_format.md` Decision 2.
- **Free only.**
  Every external resource linked in a lesson (videos, courses, books, articles) must be free to access.
  Every lab must run on free compute (laptop CPU, Colab, Kaggle, free credits); see `course_format.md` Decision 5.
- **External resources section.**
  Every lesson ends with a curated list of the best free resources on its topic (3Blue1Brown, Karpathy, university lecture recordings, free online courses, blog posts), each with a note on what it is good for.
- Follow `course_format.md` for lesson structure, the read-tutor-problems-lab order, and the per-lesson quality bar; do not mark a lesson done until every item holds.
- Write stable units (0-5 and 11-13) as far ahead as time allows; write fast-moving units (6, 9, 10, 14, 15, 16, 17, 20) about one unit ahead of the owner.
  Before writing a unit, calibrate depth from the owner's saved tutor states if any exist.
- Re-research fast-moving topics with web search at authoring time, and date-stamp lessons ("accurate as of").
- Every lesson defines 4-10 tutor subskills and a ready-made "tutor me on CS499 lesson ..." prompt.
- When a socratic-tutor session ends with "save state", also write the state block to `workspace/tutor/<lesson-id>.md` (overwrite; keep only the latest state).
- The falling-block puzzle environment implements Tetris-style mechanics from scratch, with no trademarked names, branding, or assets in the code or UI.
- Never use the em dash; use a plain hyphen.
  In long Markdown files, put each full sentence on its own line.
