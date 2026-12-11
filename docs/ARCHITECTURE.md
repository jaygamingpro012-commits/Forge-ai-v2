# Minecraft Forge AI: Architecture and Implementation Plan

Status: Phase 1 built and tested, with hardware profiles for the H200 NVL (default) and 48 GB cards. Phases 2–7 planned below.

## 1. Requirements analysis

The product is an AI software engineer for Minecraft. It plans, writes, builds, debugs and packages Java plugins and mods, Bedrock add-ons and datapacks, and it can run on infrastructure the owner controls.

Constraints that shape every decision:

| Constraint | Consequence |
|---|---|
| The owner has no PC and works from a phone | Everything runs on one rented GPU machine, opened in a phone browser. The UI is phone-first. Images are built by GitHub Actions, not locally. |
| Pay-per-hour GPU | One container holds everything, so start and stop are one click. All state lives on a persistent volume (`/workspace`) so stopping the pod loses nothing. |
| The model is an existing open-weight model | The platform is independent of any single provider, but the model itself is not "trained by us". The UI and docs name the real model. |
| Open models invent APIs more often than frontier models | Version-specific retrieval (Phase 2) and real compilation with an automatic fix loop (Phases 3–5) matter more than the model choice. A build is the only proof that code works. |

## 2. System architecture

```
Phone browser
   │  HTTPS (pod proxy) + bearer token
   ▼
┌──────────────────────────── GPU pod (one container) ────────────────────────────┐
│  Web UI (static, no build step)                                                  │
│  Forge API (Starlette)                                                           │
│   ├─ Projects + files (sandboxed paths)        ├─ Chat / agent orchestrator (P4) │
│   ├─ Provider layer ──► vLLM (local, :8000)    ├─ Knowledge engine / RAG (P2)    │
│   │                 └─► optional external API  ├─ Build runner (P3, sandboxed)   │
│   └─ SQLite (+ sqlite-vec in P2)                                                 │
│  /workspace volume: forge.db, projects/, hf-cache/, docs index, build cache      │
└──────────────────────────────────────────────────────────────────────────────────┘
```

**Launcher and hardware profiles.** `python -m forge` runs `forge/launch.py`: it resolves `FORGE_PROFILE` (see `forge/profiles.py`) into a model and `vllm serve` flags, checks the GPU with `nvidia-smi`, turns on NVIDIA's CUDA forward-compatibility libraries when the host driver is older than the image's CUDA needs, points vLLM/Triton/FlashInfer kernel caches at the volume, starts vLLM in its own process group, and serves the platform. `/api/system` reports GPU, profile, model-server state, disk space and plain-language warnings; `/api/system/log` tails `vllm.log`; `/api/system/model/restart` restarts vLLM. The UI shows all of it, because the owner has no terminal.

**Managed provider.** The provider for the pod's own GPU is marked `managed`. On every start its model, URL and request fields are synced from the profile, so moving the volume to a different GPU never leaves a stale model name. It can be renamed or un-defaulted, not edited or deleted.

**Thinking models.** Qwen3.8 emits reasoning separately (vLLM `--reasoning-parser qwen3`). The provider yields typed stream events (text, reasoning, finish, usage); chat forwards reasoning as `thinking` SSE events, stores only the answer, and records token counts and speed per message. The thinking level is sent as `chat_template_kwargs` to the managed provider only, since hosted APIs may reject unknown fields.

**Provider abstraction.** Everything calls `ModelProvider.stream_chat()`. The one implementation in Phase 1 speaks the OpenAI chat-completions protocol, which vLLM, SGLang, llama.cpp `llama-server`, Ollama, LM Studio and most hosted APIs all support. Providers are stored in the database; API keys are never stored, only the *name* of the environment variable that holds them.

## 3. Technology choices

| Area | Choice | Why (and where it differs from the suggested stack) |
|---|---|---|
| API | Starlette + pydantic | FastAPI is a thin layer on Starlette. Using Starlette directly keeps dependencies minimal and was testable in the build sandbox. Moving to FastAPI later is mechanical. |
| Database | SQLite (WAL) | One user, one machine, zero setup, lives on the volume. Schema is plain SQL with numbered migrations, so PostgreSQL is a port, not a rewrite, when multi-user arrives (Phase 7). |
| Vector search | sqlite-vec (Phase 2) | Same file, no extra service. pgvector when moving to PostgreSQL. |
| Job queue | In-process worker (Phase 3) | Builds are serial for one user. Redis + a queue only when remote build workers exist. |
| Frontend | Plain HTML/CSS/JS, Monaco from CDN with textarea fallback | No Node build step, nothing to compile on a phone, loads fast on mobile. React/Next.js is worth it only once the UI grows (visual builder, Phase 6). |
| Inference | vLLM | Best throughput for MoE coding models on a single GPU, OpenAI-compatible. llama.cpp supported through the same provider for CPU or small GPUs. |
| Builds | Gradle/Maven in Docker (or bubblewrap) per build, network limited to Maven repos | Generated code never runs on the host directly. |

## 4. Hardware for local inference

The target machine is **one NVIDIA H200 NVL**: 141 GB HBM3e at 4.8 TB/s, PCIe Gen5, Hopper (native FP8), up to 600 W. It is the PCIe/air-cooled sibling of the H200 SXM, with the same memory. RunPod listed it from about $3.79/GPU-hour on demand in late 2026; prices change, so check before renting.

| Profile | Model (verify on Hugging Face) | GPU memory used | Why |
|---|---|---|---|
| `h200-nvl` (default) | Qwen3.8-27B, BF16 (Apache-2.0, Aug 2026) | ~55 GB weights + KV cache for 262K context | Dense 27B hybrid-attention model with thinking. Strong agentic-coding scores for its size. Matches the official vLLM H200 recipe (BF16, TP1). |
| `h200-nvl-fast` | Qwen3.8-27B-FP8 + MTP (3 speculative tokens) | ~30 GB weights | Hopper runs the block-FP8 checkpoint natively; MTP speeds single-user decoding. |
| `h200-nvl-coder-next` | Qwen3-Coder-Next-FP8 (80B MoE, 3B active) | ~82 GB weights | No thinking, very fast decoding; fits with full 262K context. |
| `l40s` | Qwen3-Coder-30B-A3B-Instruct-FP8 | ~35–40 GB | The Phase 1 setup for 48 GB cards. |

Why not something larger on one H200 NVL: the strongest 2026 open coding models (GLM-5.x, DeepSeek V4, Kimi K3, MiniMax M3) need several H200s even at FP8/FP4. Blackwell-only formats (NVFP4, MXFP4) do not run natively on Hopper. Dense ~120B models fit only with a very small KV cache, which defeats long project context.

Settings chosen for one user: `--max-num-seqs 16` (shorter CUDA-graph capture, more memory for context), `--gpu-memory-utilization 0.92`, image/video inputs disabled on Qwen3.8 (`--limit-mm-per-prompt`), tool-call parser enabled for the Phase 4 agents. A typical 2–3 hour session costs roughly $8–12 of GPU time. Volume storage is billed separately and continues while the pod is stopped.

## 5. Database design

Implemented in Phase 1:

- `projects`: id, name, description, edition (`java`/`bedrock`), mc_version, framework, timestamps
- `conversations`, `messages`: chat per project; each assistant message records provider, model, and any error
- `providers`: name, kind, base_url, model, api_key_env (name only), is_default
- `project_events`: append-only history (created, file created/updated/deleted)
- `schema_version`: migration counter
- Migration 2: `providers.params_json` (extra request fields), `providers.managed`, `messages.meta_json` (tokens, speed, truncation)

Planned:

- P2: `doc_sources`, `doc_chunks` (version range, edition, framework, source URL, embedding)
- P3: `builds` (status, tool, log path, artifact path, duration), `file_index` (symbols, imports, hashes)
- P4: `agent_runs`, `agent_steps` (role, input, output, tokens, outcome)
- P6: `deployments` (target server, artifact, authorised_by, time)
- P7: `users`, `memberships`, `audit_log`

## 6. Multi-agent design (Phase 4)

One orchestrator drives a fixed pipeline. It does not let agents chat freely, because small open models drift and loop in free-form agent chatter.

1. **Lead Architect** turns the request into a written spec and a task list (files to create or change), and asks clarifying questions when needed.
2. **Specialist developer** (Plugin, Mod, or Bedrock, picked by project edition and framework) implements one task at a time using retrieved docs and the relevant files.
3. **Build + QA** compiles or validates for real, runs tests and checks `plugin.yml` / `manifest.json`.
4. **Debugger** gets the compiler output and the files involved, and proposes a minimal diff. It gets at most 4 attempts per error signature, then stops and reports the blocker.
5. **Security** and **Performance** reviewers read the final diff (permission checks, SQL building, main-thread I/O, scheduler leaks).
6. **Documentation** writes the README, commands, permissions and config guide.

The Database Engineer is a prompt profile used by the developer step when the spec includes storage. Each step is logged to `agent_steps`, so a run can be replayed and audited.

## 7. Development workflow

Request → spec (user approves) → plan → implement task by task → build → fix loop → tests → reviews → package → docs. Every file change is a git commit in the project folder (Phase 3), so any step can be rolled back. Destructive actions (delete project, delete files, deploy) need explicit confirmation.

## 8. Major technical risks

| Risk | Mitigation |
|---|---|
| Open model invents Paper/Bedrock APIs | Version-specific RAG with source links; compile everything; the fix loop uses real compiler errors; javap/API index check for symbols (P2–P3). |
| GPU availability or price changes | The provider layer lets any OpenAI-compatible endpoint stand in. The platform runs without a GPU for editing and builds. |
| Cold start (model download on each new pod) | Model cache on the persistent volume. Only the first start downloads. |
| Generated code harming the host | Builds run in a sandbox with CPU/memory/time limits and network limited to dependency repos. Nothing generated runs in the API process. |
| Pod exposed to the internet | Mandatory access token (the app refuses to start without one), constant-time comparison, no secrets in the database. |
| Large projects overflow context | File index and retrieval of relevant files and symbols, never the whole repo (P3). |
| Phone-only owner can't debug infra | One image, one start script, all logs readable in the UI (P3 bottom panel). |

## 9. Phased plan

| Phase | Scope | Done when |
|---|---|---|
| **1 Foundation** ✅ | API, SQLite, provider layer, auth, projects, sandboxed file editing, streaming chat with project context, save code from chat into files, phone-first UI, Docker image + CI, H200 NVL profiles + Server panel | 29 automated tests pass (incl. H200 profile, launcher, thinking stream, DB upgrade); UI driven end-to-end in a phone-size browser |
| 2 Knowledge | Ingest Paper/Spigot javadocs, Bedrock docs, Fabric/NeoForge docs per version; chunk + embed; retrieval in chat with source links; deprecation flags | Answers cite version-matched sources; eval set of 50 API questions |
| 3 Dev engine | Git per project, diffs and rollback, file/symbol index, sandboxed Gradle/Maven builds, Bedrock JSON/manifest validation, `.mcpack` packaging, terminal/log panel, JAR download | A Paper plugin template builds to a JAR inside the platform |
| 4 Agents | Orchestrator + roles above, approval gates, run history | "Make a /heal plugin" goes request → working JAR unattended |
| 5 Debug + tests | Crash-report and log parser, fix loop with attempt limits, MockBukkit tests, regression runs | Seeded bugs fixed automatically in a test suite |
| 6 Advanced | Visual GUI/skill-tree builder, test server (Paper in Docker), compatibility checker, authorised deploy to a server over SFTP | Plugin deployed to a test server and checked in its log |
| 7 Production | Multi-user, PostgreSQL, audit log, security audit, installer | External security review passes |

## 10. Directory structure

```
forge-ai/
├─ backend/
│  ├─ forge/
│  │  ├─ app.py            routes, auth, error handling
│  │  ├─ config.py         env-based settings
│  │  ├─ profiles.py       hardware profiles (H200 NVL default) → vLLM flags
│  │  ├─ runtime.py        GPU checks, CUDA compat, vLLM process, log tail
│  │  ├─ launch.py         pod entry point (python -m forge)
│  │  ├─ db.py             SQLite + migrations
│  │  ├─ prompts.py        system prompt with project context
│  │  ├─ providers/        model-provider abstraction
│  │  └─ services/         projects, providers, chat
│  └─ tests/               end-to-end API tests
├─ frontend/               index.html, app.js, styles.css
├─ deploy/                 Dockerfile, start.sh
├─ docs/ARCHITECTURE.md
└─ .github/workflows/      test + build image on push
```

## What is honestly not done yet

- The Docker image and the H200 NVL launch have **not** been run on a real GPU: the build sandbox has no GPU and cannot pull the vLLM image. The launcher, profiles, GPU checks and process handling are tested with simulated `nvidia-smi` output and a stand-in `vllm` program; the first start on an H200 NVL pod is the real test.
- The `h200-nvl` profile follows the vLLM recipe for Qwen3.8-27B on H200. The thinking levels rely on the model's chat template (`enable_thinking`, `reasoning_effort`); if a vLLM release ignores them, the model simply thinks at its default level.
- The model currently gets no documentation retrieval (Phase 2), so it can still invent APIs. The system prompt tells it to say when it is unsure and that its code is untested.
- No builds, agents or deployment yet (Phases 3–6).
