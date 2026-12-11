# Minecraft Forge AI

A self-hosted AI development platform for Minecraft plugins, mods and add-ons. It runs an open-weight coding model on a GPU you rent, and you use it from your phone's browser.

**Built for one NVIDIA H200 NVL (141 GB).** The default profile serves **Qwen3.8-27B** (Apache-2.0) in full BF16 precision with its native 262K-token context, so the AI can read a whole plugin at once. It thinks before it answers; you choose how long with the **Think** menu next to Send.

**Phase 1 features:** projects, a file editor, streaming AI chat that knows your project's edition, version, framework and files, one-tap "Save to project" for code the AI writes, swappable model providers, token login, and a **Server** panel that shows the GPU, the model's start-up log and a restart button. See `docs/ARCHITECTURE.md` for the full plan.

## Run it on an H200 NVL with no PC (phone only)

1. **Put the code on GitHub.** In your `Forge-ai` repository tap **Add file → Upload files**, upload `forge-ai-source.zip`, and commit to `main`. GitHub Actions unpacks it, runs the tests and builds the image `ghcr.io/<your-github-name>/forge-ai:latest` (this can take 20 minutes or more because the vLLM base image is large; watch it under **Actions**). Under **Packages** in your GitHub profile, set the package to public (or give RunPod a registry login).
2. **Create a RunPod pod** with the **H200 NVL** GPU (1 GPU) and:
   - Container image: `ghcr.io/<your-github-name>/forge-ai:latest`
   - Volume: **150 GB** mounted at `/workspace` (model download about 56 GB, plus compiled kernels and your projects; room to try the other H200 profiles)
   - Expose HTTP port: `7860`
   - Environment variable `FORGE_AUTH_TOKEN`: a long random password
   - Nothing else is needed: `FORGE_PROFILE` already defaults to `h200-nvl`.
3. **Open it.** Use Connect → HTTP 7860 and enter your token. On the first start the model downloads and loads onto the GPU, often 10–20 minutes. Open **Files → Server → Model log** to watch it; it is ready when the log says "Application startup complete" and the model dot turns green. Later starts reuse the download and compiled kernels from the volume and take a few minutes.
4. **Stop the pod when you're done.** Your projects stay on the volume. Storage keeps costing a little while the pod is stopped.

An H200 SXM works with the same settings. Using a volume from the older 48 GB setup is fine: the platform switches its model automatically, and the Server panel warns you if the volume is too full for the new download.

## Hardware profiles

Set `FORGE_PROFILE` in the pod to choose. All of them fit one H200 NVL.

| `FORGE_PROFILE` | Model | Download | Best for |
|---|---|---|---|
| `h200-nvl` *(default)* | Qwen3.8-27B, BF16, 262K context | ~56 GB | Best code quality. Thinks before answering. |
| `h200-nvl-fast` | Qwen3.8-27B-FP8 + multi-token prediction | ~32 GB | Roughly twice as fast, small quality cost. Also fits 80–96 GB cards. |
| `h200-nvl-coder-next` | Qwen3-Coder-Next, FP8 (80B MoE, 3B active), 262K | ~82 GB | Instant answers with no thinking step. |
| `l40s` | Qwen3-Coder-30B-A3B, FP8, 64K | ~31 GB | Cheaper sessions on a 48 GB card (L40S, RTX 6000 Ada, A40). |
| `custom` | whatever you put in `FORGE_MODEL_NAME` | | Trying another model. Add its vLLM flags in `FORGE_VLLM_ARGS`. |

## Thinking

Qwen3.8 reasons before it writes code. The **Think** menu sets how long: *off* answers right away, *low/med* suit everyday edits, *high* is for hard bugs and big features. *Auto* uses `FORGE_THINKING` (default `medium`). Tap **Thought for N s** above a reply to read the reasoning. If a reply says the model "spent its whole token budget thinking", ask again with a lower setting.

## Settings (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `FORGE_AUTH_TOKEN` | *(required)* | Login token. Nothing starts without one. |
| `FORGE_PROFILE` | `h200-nvl` | Hardware profile (table above) |
| `FORGE_THINKING` | `medium` | Default thinking: `off`, `low`, `medium`, `high` |
| `FORGE_MODEL_NAME` | from profile | Hugging Face model vLLM serves (profile-specific flags are dropped if you change it) |
| `FORGE_MAX_MODEL_LEN` | from profile | Context length in tokens |
| `FORGE_GPU_UTIL` | from profile | Share of GPU memory vLLM may use (0.30–0.98) |
| `FORGE_VLLM_ARGS` | | Extra `vllm serve` flags |
| `FORGE_SKIP_MODEL` | `0` | `1` = don't start vLLM (use an external provider instead) |
| `FORGE_DATA_DIR` | `/workspace/forge-data` | Database, projects and `vllm.log` |
| `FORGE_CACHE_DIR` | `/workspace/cache` | Compiled GPU kernels, so restarts are faster |
| `HF_TOKEN` | | Only needed for gated Hugging Face models (the Qwen models are not gated) |

You can add other model servers (llama.cpp, Ollama, or an optional hosted API) in **Model settings**. For a hosted API, put its key in an environment variable and enter that variable's name, never the key itself. **Extra request fields** (JSON) lets you set things like `{"temperature": 0.2}` per provider.

## If something goes wrong

Everything below is visible in **Files → Server** and **Model log**, no terminal needed.

| What you see | What to do |
|---|---|
| Warning that the GPU is too small for the profile | Rent an H200 NVL, or set `FORGE_PROFILE=l40s` for a 48 GB card. |
| Warning about an old GPU driver | The platform uses NVIDIA's compatibility libraries automatically. If the model still fails, deploy the pod on a machine with a newer CUDA version (RunPod lets you filter by CUDA version). |
| Model log ends with "out of memory" | Set `FORGE_MAX_MODEL_LEN=131072` and restart the pod. |
| Model log shows an unknown model or architecture | The vLLM in the image is too old for the model. Re-run the GitHub build (it uses the newest vLLM) or use `h200-nvl-coder-next`. |
| Replies pause for many seconds between messages | Kernels are still compiling; it gets faster as the cache on the volume fills. If it persists, try `h200-nvl-coder-next`. |
| Model server "stopped" | Read the last lines of the Model log, then tap **Restart model**. |

## Develop and test

```bash
pip install -r requirements-dev.txt
cd backend && python -m pytest -q tests
FORGE_AUTH_TOKEN=dev FORGE_SKIP_MODEL=1 python -m forge   # http://localhost:7860
```
