# Halo Competition — Handoff Notes

Context file for continuing this work in Claude Code. Read it fully before replying.

---

## 1. Who I am and how to teach me

- **Ateeksh (AtuPaji)**, 3rd-year undergrad at UPES + online BSc Data Science at IIT Madras.
- Strong at React, FastAPI, Flask. **Weak at Docker** and want to learn it properly through this project.
- New to post-training, multi-GPU training and cloud GPU jobs. This is my first time.
- Competing with one friend (team of 2, both undergrads).

**How to teach me (important):**
- **Socratic and hands-on.** Give me small steps, let me run things, ask me questions, then correct me.
- **Don't paste full solutions.** Give me the pieces and hints, and let me assemble commands and configs myself.
- **Explain simply and gradually.** Dense, front-loaded walls of text are hard for me to follow. One idea at a time, with analogies to things I know (Flask, web dev).
- End each step with something for me to run and/or a question to answer.
- Don't run paid GPU jobs for me. I run them myself after checking a `--dry-run`.

---

## 2. The competition

- **White Circle Halo Post-Training Competition**, online, **Dec 1–10, 2026**. I'm accepted. Today is around Dec 4, so **about 6 days left**.
- Built on **Halo**, White Circle's open-source post-training framework: https://github.com/whitecircle/halo
- About 16–19 tracks in two halves:
  - **Optimization tracks**: make Halo faster or leaner (systems and engineering work).
  - **Post-training tracks**: post-train a model for a task you pick.
- Partners include OpenAI, Google DeepMind, Mistral, Meta, NVIDIA, Hugging Face, Modal, Baseten, Nebius and others. The prize pool was reported as growing to about $400k cash and credits, with $5M in compute.
- The field is mostly PhDs and US/EU people. My strategy: **don't try to beat Berkeley at research.** Ship one small thing that works, measure it honestly, write it up well. The write-up matters a lot.
- I still need to check the official track rules and submission format on whitecircle.com/halo/competition (I couldn't fetch that page automatically) and the organizers' Discord.

---

## 3. Credits (per participant) and their status

| Partner | Amount | Use | Status |
|---|---|---|---|
| WhiteCircle | $500 | Grading agent trajectories for RL | — |
| Modal | $200 | Serverless GPUs + sandboxes | **Not received yet** |
| Baseten | $200 | Sandboxes for rollouts, API credits for data gen | **Account "under review"** (new account); email support with competition name if it stays stuck |
| **Hugging Face** | 150 credits | Compute for Halo runs (HF Jobs) + Spaces | **Active: $150 shows in billing** |
| Nebius Token Factory | $150 | Synthetic data generation with open models | Received |
| Meta | $100 | Label/generate data | Received |
| OpenAI | $100 | API + Codex | Received |
| Mistral | $100 + 2 months Pro | API + Mistral Vibe | **Not received yet** |
| OpenRouter | $15 | Many models behind one API, for data gen + judging | Received |
| Lovable | 100 credits | Demos/tools | Received |
| Firecrawl | 10,000 credits | Web search/scraping for datasets | Received |
| NVIDIA | $100 | GPU compute | **Not received yet** |
| Tavily | 50,000 credits | Web search/scraping | Received |

**What the tools are, grouped by the job they do in a post-training project:**
1. **Run training (GPUs):** Hugging Face Jobs, Modal, NVIDIA
2. **Make training data:** Nebius, OpenRouter, OpenAI, Mistral, Meta, Baseten APIs, Firecrawl/Tavily (scraping)
3. **Judge/grade outputs (for RL):** WhiteCircle, sandboxes (Modal/Baseten), LLM-as-judge via OpenRouter
4. **Show it off:** HF Spaces, Lovable

**Budget warning:** GPU credits are small. Always smoke-test cheaply (short runs, `--max_steps`, `--timeout`) before real runs.

HF account: username `rlAlgoLol`. HF Jobs **works without Pro**; my credits cover it. My hello-world job ran fine.

---

## 4. What I learned about the Halo repo

- Halo trains **Hugging Face models directly**; checkpoints stay compatible with `from_pretrained`. Its trainers **extend TRL/Transformers trainers**.
- Methods: SFT (full, LoRA, QLoRA), preference (DPO, SMPO, KTO), GRPO family (offline, online RLVR, async with environments), distillation, reward modeling, classification, embedding.
- Multi-GPU: PyTorch FSDP2, plus EP/TP/CP/ETP/PP parallelism for MoE and dense models.
- Size: `halo/` is about 121k lines of Python, `tests/` about 380k. **Don't dump the whole repo into context.**
- The repo **already ships its own map for AI agents**, so no tree-map/mind-map is needed:
  - `CLAUDE.md` (and `AGENTS.md` symlink): the rulebook
  - `agent-docs/`: the full technical reference
  - `human-docs/`: short guides (`quickstart.md`, `choosing-a-method.md`, `huggingface-jobs.md`, `installation.md`, `training-methods/sft.md`)
  - `skills/`: 12 Claude Code skills. Auto: `parallelism`, `optimize`, `debug`, `docs`, `voice`, `visuals`. User-invoked: `/launch`, `/checkpoints`, `/data`, `/add-model`, `/rl-setup`, `/write-tests`
- **Halo runs ONLY inside its Docker image.** Don't `pip install` the training stack locally; the compiled kernels exist only in the image.
  - Images: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H100/H200) and `:blackwell-1.3.0` (B200/B300)
- **Check out the `v1.3.0` tag** when reading code (`git checkout v1.3.0`), so the code I read matches the image I run. `main` moves ahead of the published images.

**Plan for understanding the repo (not started yet):**
1. Read `human-docs/quickstart.md`, `human-docs/choosing-a-method.md`, `agent-docs/reference/why-this-framework.md` myself.
2. Trace one path end to end: `scripts/training/sft.py` → `halo/trainers/sft.py` → `halo/trainers/distributed_trainer.py`.
3. Use Claude as a tutor: I guess what a file does first, then Claude corrects me.
4. For breadth, use subagents with narrow questions so raw file reads don't pollute the main context.
5. Write my own one-paragraph mental model of the architecture.

---

## 5. Concepts we covered

**Halo vs LoRA:** Halo is a *tool/framework* (like Flask). LoRA is a *technique* (like caching) that Halo can run. Two independent questions:
- *Which weights to update?* Full fine-tune (all weights, expensive, often multi-GPU) vs **LoRA** (freeze the model, train small add-on matrices, often under 5% of parameters, fits on one GPU). Analogy: rewriting the textbook vs adding sticky notes.
- *What signal to learn from?* **SFT** ("copy this answer"), **DPO** ("A is better than B"), **GRPO/RL** ("try it, I'll score you").
These combine freely (SFT+LoRA, DPO+LoRA, full GRPO, ...).

**Docker, four ideas:**
1. **Image** = frozen box with OS, Python, libraries and code pre-installed. Doesn't run by itself.
2. **Container** = a running copy of an image. Runs one command, then stops. Its disk is thrown away.
3. **Registry** = where images are stored. `python:3.12` is short for `docker.io/library/python:3.12` (Docker Hub is the default). Halo's image lives on Amazon ECR Public, so it needs the full address. Name format: `registry/owner/name:tag`.
4. **Volume** = an outside folder plugged into the container. Files written there survive after the container dies. On HF Jobs: `-v hf://buckets/<user>/halo-runs:/outputs`.

**HF Jobs vs Spaces:** Jobs = temporary GPU machines that run a command and finish (**training happens here**). Spaces = always-on web demos (show off the model afterward).

**Where `halo` comes from on HF's machine:** it's inside the image, the same way Python was inside `python:3.12`.

---

## 6. The project plan

**Project:** a persona-consistency fine-tune. Teach Qwen (Qwen3-4B) to stay in character as an anime-style persona.
- For the resume and the write-up, frame it as **"persona-consistency fine-tune"** and measure it. For example: "stays in character in X% of 100 test prompts vs Y% for the base model."
- Open design question for me to think about: if all training conversations are short and friendly, what happens when a user asks the model a hard math question? (Data diversity: mix in harder or off-topic prompts where the persona still answers correctly.)
- Still need to decide with my teammate: post-training track vs optimization track. This project fits a post-training track.

**Step-by-step plan:**
1. **Smoke test** the stock Halo example on HF Jobs with `--max_steps=50`. *(Next task, see section 7.)*
2. **Generate data** with Nebius/OpenRouter: a strong model writes a few hundred in-character conversations → `.jsonl`. Can happen in parallel with step 1.
3. **Upload** the `.jsonl` to the HF Hub as a **private dataset repo**. The job runs on HF's machine and can't see my laptop.
4. **Copy** the example config into my own YAML. Change only `dataset:` (and `max_steps` / epochs). Note: `dataset` **can't** be set on the command line; it must be in the YAML. Mount my config folder with `-v ./configs:/configs:ro` (see the "Your own config and dataset" section of `human-docs/huggingface-jobs.md`).
5. **Train** on HF Jobs, and push the LoRA adapter to the Hub (`--push_to_hub=true --hub_model_id=rlAlgoLol/...`).
6. **Evaluate**: base model vs my model on the same prompts. This produces the resume number. Don't skip it.
7. *(Optional)* **Demo** on an HF Space.
8. **Write-up** + public GitHub repo + HF model card. Resume line written as a project with a metric.

**SFT data format** (one conversation per line; the example config uses `conversation_field: messages`):
```jsonl
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```
Rows longer than `max_length` are **dropped, not truncated**.

**Example config I'll start from:** `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`
- Model `Qwen/Qwen3-4B-Instruct-2507`, dataset `HuggingFaceH4/ultrachat_200k@train_sft`, LoRA r=64, alpha=128, all attention + MLP projections, 1 epoch.
- **Gotcha:** 1 full epoch on about 200K conversations = hours of GPU time. Always add `--max_steps` for tests.
- **Gotcha:** it sets `report_to: wandb`. Add `--report_to=none` unless W&B is set up.

---

## 7. Where we stopped: the current task

**Done so far:**
- Installed `huggingface_hub` (>= 1.8.0), logged in with `hf auth login`.
- Ran my first container: `hf jobs run python:3.12 python -c "print(...)"` → it printed and said `completed`. Billing showed $0.00 because the cost was a tiny fraction of a cent and billing updates with a delay.

**Next, in order:**
1. Run `hf jobs hardware` and find the **h200 hourly price**. Work out: if a smoke test takes ~20 minutes (including image and model download), what does it cost, and how many runs fit in $150?
2. Create the bucket: `hf buckets create halo-runs --private`
3. **Build the Halo smoke-test command myself** with `--dry-run` (free, submits nothing). The pieces:

| Piece | Flag |
|---|---|
| GPU | `--flavor h200` |
| Safety limit | `--timeout 1h` |
| HF token | `--secrets HF_TOKEN` (export `HF_TOKEN` first if needed) |
| Memory setting | `-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Volume | `-v hf://buckets/rlAlgoLol/halo-runs:/outputs` |
| Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Command | `halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` |
| Overrides | `--output_dir=/outputs/smoke --max_steps=50 --report_to=none` |

   - Order: hf flags → image → `--` → command → `--` → overrides.
   - `--` means "everything after this belongs to the next program, not to me."
   - The reference version is in `human-docs/huggingface-jobs.md` → "SFT from the CLI". **Let me write it first, then compare.**
4. Show the command + dry-run output to Claude for review. Then swap `--dry-run` for `--detach`, run it, watch logs/status (find the right `hf jobs` subcommand via `hf jobs --help`), and confirm the checkpoint lands in the bucket.

**Open questions I owe answers to:**
- Why does Halo's first example use LoRA on one GPU instead of a full fine-tune on 8? What is it protecting me from?
- After the job's machine is thrown away, where does the trained adapter live, and how does the eval step get it?
- The data-diversity question from section 6.

---

## 8. Things to remember

- Change **one thing at a time**: stock example first, then my data. If run 1 fails, it's setup, not data.
- Always set `--timeout` on paid jobs.
- Save everything to the bucket or Hub. The container disk dies.
- Keep test strings, job names and logs clean. They end up in screenshots and write-ups.
- Resume proof that counts: public GitHub repo, HF model with a model card, the write-up, and the acceptance email. Write the resume line as a project with a metric, not "participated in."
