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

- Phase: infrastructure is set up; no lessons or labs exist yet.
  Wait for the owner's go-ahead before writing lessons.
- All planning decisions are in `course_format.md`.
- The laptop is configured for unattended overnight runs (no sleep on AC power, lid close does nothing).

## Infrastructure

- GitHub: https://github.com/wind3264/cs499 (public, branch `main`); `gh` is logged in as the owner.
- Site: Astro + Starlight in `site/`, currently a placeholder home page.
  Live at https://cs499.vercel.app via Vercel project `akim-a362/cs499` (root directory `site`, framework Astro), connected to the GitHub repo so pushes to `main` deploy.
  The Vercel CLI is logged in; use `npx vercel`.
- Database: Neon Postgres (free tier, Washington D.C. region), attached to the Vercel project; use `DATABASE_URL`.
  Neon also injected unused `AWS_*` and `NEON_AI_GATEWAY_*` variables; ignore them.
- Auth: Better Auth with GitHub sign-in (chosen, not yet implemented).
  One GitHub OAuth app with redirect URIs `https://cs499.vercel.app/api/auth/callback/github` and `http://localhost:4321/api/auth/callback/github`.
  Env vars (Production and Development): `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`, `BETTER_AUTH_SECRET`, `BETTER_AUTH_URL`.
- Local dev env: `npx vercel env pull site/.env.local --environment=development --yes` (gitignored by `.env*`).
  Never print, commit, or paste secret values.
- Next build steps: KaTeX and the lesson template in the site, the progress UI (localStorage plus sign-in sync), `labs/` uv workspace with the `cs499 start` CLI, `solutions/`, then lessons from Unit 0.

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
- Write stable units (0-5, 2, 3, 11, 12, 13) as far ahead as time allows; write fast-moving units (6, 9, 10, 14, 15, 16, 17, 20) about one unit ahead of the owner.
  Before writing a unit, calibrate depth from the owner's saved tutor states if any exist.
- Re-research fast-moving topics with web search at authoring time, and date-stamp lessons ("accurate as of").
- Every lesson defines 4-10 tutor subskills and a ready-made "tutor me on CS499 lesson ..." prompt.
- When a socratic-tutor session ends with "save state", also write the state block to `workspace/tutor/<lesson-id>.md` (overwrite; keep only the latest state).
- The falling-block puzzle environment implements Tetris-style mechanics from scratch, with no trademarked names, branding, or assets in the code or UI.
- Never use the em dash; use a plain hyphen.
  In long Markdown files, put each full sentence on its own line.
