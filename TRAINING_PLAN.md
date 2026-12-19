# Free training plan, part by part

This plan trains Vidya for free, using Kaggle and Colab GPU quotas plus your own
laptop. Every session saves a checkpoint and the next one resumes from it, so
the work can be split across days or weeks. Each part ends with a benchmark
run, so you can see whether it helped.

Two sizes fit free GPUs:

| Profile | Parameters | Context | Long variant |
|---|---:|---:|---:|
| `small` | 101M | 1,024 | `small-long`, 4,096 |
| `base` | 304M | 2,048 | `base-long`, 4,096 |

The 8B profile cannot be pretrained for free: it needs tens of thousands of GPU
hours. Part 6 covers the free way to reach 8B quality.

GPU-hour figures are estimates for one free T4 at FP16. The first training
session prints the real tokens per second, and you should replan from that.

## Part 0: Baseline (laptop, minutes)

```sh
python benchmarks.py fetch
python benchmarks.py run --data DATA --checkpoint RUN/step-... --limit 300 --out runs/bench.jsonl
```

The TinyStories pilot scores near chance, which is the starting point:

| Benchmark | Pilot score |
|---|---:|
| HellaSwag | 35% |
| ARC-Easy | 22% |
| MMLU | 17% |
| GSM8K | 2.5% |

## Part 1: Data (Kaggle CPU session or laptop, a few hours, no GPU quota)

```sh
python recipes/open_data.py pretrain --out /tmp/open --tokens 2.5e9
python prepare.py /tmp/open/web.jsonl /tmp/open/code.jsonl /tmp/open/math.jsonl \
    --profile small --out DATA --scratch /tmp --provenance "<printed by open_data>"
```

* The mix is 75% educational web text (FineWeb-Edu), 15% permissively
  licensed code and 10% math (OpenWebMath).
* It needs about 10 GB of temporary text and about 5 GB of token shards.
* On Kaggle, save the output as a private dataset. Section A of
  `recipes/free_gpu.ipynb` does all of this.

## Part 2: Pretrain `small` (Kaggle GPU, about 25 GPU hours, about one week of free quota)

```sh
python recipes/free_gpu.py --data DATA --runs RUNS --profile small --tokens 2.5e9 --minutes 600
```

* Run section B of the notebook once per session. Each session trains for up
  to 10 hours, saves, scores a quick benchmark and prunes old checkpoints.
* Checkpoints carry over to the next session in one of three ways:
  * the notebook's previous output, attached as input;
  * a Google Drive folder on Colab;
  * `--hub-repo` and a private Hugging Face repo.
* T4 and P100 GPUs train in FP16 with loss scaling. This was added for this
  plan, because those GPUs have no bfloat16.

**What it can do afterwards (estimate):**
* It writes fluent English paragraphs and short, simple code.
* It knows common facts but often gets details wrong.
* That is roughly GPT-2-small level, about 30% on HellaSwag and 40% on
  ARC-Easy.
* It does not follow instructions yet.

## Part 3: Chat tuning (free GPU, 2–4 hours)

```sh
python recipes/open_data.py sft --out SFT --examples 60000
python finetune.py --data DATA --base RUNS/.../step-<last> --train SFT/train.jsonl \
    --valid SFT/valid.jsonl --run RUNS/sft --steps 3000 --batch 8 --accumulate 4 --lr 1e-4
```

The chat data comes from SmolTalk (Apache-2.0).

**Afterwards:**
* It answers questions, summarizes, rewrites and holds a short conversation.
* Its answers are simple and sometimes wrong.
* It knows to stop at the end of an answer.

## Part 4: Tool use for the agents (laptop, then free GPU, 2–4 hours)

```sh
python recipes/tool_traces.py --out TRACES --count 6000
python branch_pilot.py --data DATA --base RUNS/sft/step-<last> --out LONG --profile small-long
python finetune.py --data LONG/data --base LONG/initial --train TRACES/train.jsonl \
    --valid TRACES/valid.jsonl --run RUNS/tools --steps 2000 --batch 2 --accumulate 16 --lr 5e-5
```

* The traces come from real runs of the coding and computer tools, with bugs
  verified by tests, so no AI-written text is involved.
* They are 1,300 to 3,000 tokens long, so this part uses the 4,096-token
  `small-long` variant.
* Mix in about 20% of the chat data so chatting doesn't degrade.

**Afterwards:**
* It uses the tool-call format and runs the explore, edit and test loop on
  small projects like the training ones.
* It operates simple app flows when you approve each step.
* It declines unsafe requests it has seen.
* Expect it to break on unfamiliar or larger tasks.

## Part 5: Learn from test results (free GPU, a few hours)

`reinforce.py` rewards answers that pass checks, such as math answers or code
that passes tests. This sharpens Parts 3 and 4 without new data.

## Part 6: Grow

There are two routes, depending on budget:

* **Free, a little slower:** repeat Parts 1–5 with `base` (304M). Use
  `--tokens 3e9` (about 3–4 weeks of free quota) or 6e9 (about 6 weeks).
  * The result is around GPT-2-medium level, with clearly better writing and
    code.
* **Free, strongest result:** fine-tune open 8B weights with QLoRA on a free
  T4, using the dialogue, tool-trace and evaluation parts of this repo.
  * This trains small adapter weights on a 4-bit copy of the base model.
  * It gives Llama-3.1-8B-class ability in hours.
  * The base model's license applies.
  * The pipeline needs a QLoRA path added, because finetune.py is
    full-parameter today.

## Open weights on Kaggle (Qwen3 base, free T4 GPU)

The quickest strong model: fine-tune an open base instead of pretraining. Each Kaggle
session runs up to 12 hours; training pauses about 45 minutes before the limit, saves,
and the next session continues from that step.

One time, on kaggle.com: create an account and verify your phone number (needed for GPUs
and internet). On this computer: `pip install kaggle`, then `kaggle auth login`.

```sh
python recipes/kaggle_push.py                     # upload the code (private) and start session 1
python recipes/kaggle_push.py --status            # running, complete or error
python recipes/kaggle_push.py --continue --skip-code   # next session, from the last output
python recipes/kaggle_push.py --download out      # log, adapters and the exported bundle
```

| Profile | Steps | Sessions on a T4 | Notes |
|---|---|---|---|
| `qwen3-1.7b` (default) | 3000 | 1, about 6–9 hours | Proves the whole pipeline; runs in plain fp16 |
| `qwen3-8b` | 3000 | 3–4 (about 26+ GPU hours) | `--profile qwen3-8b`; QLoRA (4-bit base) |

Add `--prefer 500` for preference tuning on checked maths answers (slow on a T4).
Settings and progress are in the session log; `work/pipeline.json` lists finished stages.

## Honest limits at these sizes

* Under 1B parameters, MMLU stays near chance, GSM8K near zero and HumanEval in
  the low single digits. Those skills appear with scale.
* The small models are good for learning the whole pipeline end to end, for
  fast local use and for narrow tasks you fine-tune them on. They do not
  replace a large assistant.
* Benchmarks you train on stop meaning anything. `prepare.py` keeps
  validation and test splits apart, and nothing here trains on the benchmark
  sets.
