# Feedback, reasoning, agents, image generation and web research

Untested development source. First follow [chat setup](CHAT.md). A trained
Vidya chat bundle is required. No model, GPU time or web service is included.
Install requirements-extras.txt on the future inference host for image and
online features. The switches below are independent.

```sh
python chat.py /path/to/vidya-int4 --web --art-model /path/to/stable-diffusion
```

## Review an answer or delegate a task

**Model review** adds two local passes before the final generation. Vidya
drafts a possible answer and checks it against the question, recent turns
and available evidence. The final model can use the resulting suggestion
when it fits. This costs extra time. The same model can repeat its errors.
There is no independent proof of correctness.

Chat Agent does not enable online search. Wikipedia lookup requires
--web and an explicit grounding request. HTTP Python calculations require
--compute on loopback. See [live and chat permissions](LIVE.md#permission-boundaries).

**Agent** supersedes Auto tools. It selects up to four sequential read-only
actions, using previous results to select the next call. A repeated action,
invalid response, cancellation or a finish decision ends the loop. The allowed
actions are arithmetic, local time and document lookup when Documents is on.
The agent cannot send messages, run shell commands or modify files. In API
requests add `"vidya":{"agent":true,"review":true,"documents":true}`.
Explicit slash commands take precedence. Long prompts or small contexts can
prevent review or tool selection. Results depend on instruction training.

## Public internet

Online access is off until the server starts with --web. Use these commands
at the beginning of a new message.

| Command | Effect |
|---|---|
| /web solar eclipse | Search via the DDGS DuckDuckGo backend |
| /read https://example.org/ | Extract static text from a public page |
| /research solar eclipse | Search and try opening the first two results |

Search terms leave the device. Destination sites receive page requests.
Avoid secrets and personal data in queries or URLs. The web helper never
sends saved notes, the chat transcript or the local document collection.
It checks robots.txt, restricts direct page reads to public HTTPS addresses,
rejects redirects, limits response size and does not sign in or run scripts.
Search snippets remain available when page reads fail. Web pages are
untrusted. Check the links under Context supplied. This is bounded public
text retrieval, not an interactive browser or a bulk crawling service.

## Create an image

Use Create image, enter an original description and choose Generate locally.
Download the PNG before closing. Configure a trusted local Stable Diffusion
1.x Diffusers directory with SafeTensors and a working safety checker.
This separate pretrained pipeline generates 512 × 512 images and shares the
selected device with Vidya. Allow space for both models. It loads on first
use without a hosted image API. Nothing is written to chat history by this
feature. Image creation is separate from [image questions](MEDIA.md).

## Improve using corrections

Correct answer opens an editable question and target answer. Only approve
self-contained examples you are permitted to train on. Approval stores the
pair in the private SQLite library even if Save chat is off. A normalized
duplicate prompt replaces the previous correction. Deleting browser history
does not remove training examples. The live model stays unchanged.

Enable **Corrections** in chat to supply an approved answer as a labeled
reference for a matching standalone question. Matching ignores case and
whitespace. Explicit slash commands bypass corrections. The reference is
omitted if the entire answer cannot fit. Check **Context supplied** to
see what was included. A generated answer can still disagree with it.

To replace a correction, approve a new answer for the same question.
**Forget this question** deletes the pair from the active library.
History, exported files and trained checkpoints are separate copies.
After export, a prompt hash and split label remain to prevent reassignment.
Keep private information out of corrections. The toggle is off by default.

Starting with the first export under this version, additions and edits
preserve each prompt's training or validation assignment. The initial split
uses the previous sorted rule on the current data. Earlier exports cannot be
reconstructed if the data has since changed. Use independent held-out tests
with correction lookup disabled when judging a new checkpoint.

Example pilot cycle, run later on a training host with the original prepared
corpus, private library and an unquantized distributed training checkpoint.
Set V to your private workspace. Adjust --storage if the library is elsewhere.

```sh
python feedback.py --data "$V/pilot-data" --out "$V/review-01"
python finetune.py --data "$V/pilot-data" --base "$V/base/step-000000100" \
  --train "$V/review-01/train.jsonl" --valid "$V/review-01/valid.jsonl" \
  --run "$V/candidate-01" --steps 10 --warmup 1 --accumulate 1
python compare_answers.py --data "$V/pilot-data" --baseline "$V/base/step-000000100" \
  --candidate "$V/candidate-01/step-000000010" --train "$V/review-01/train.jsonl" \
  --valid "$V/review-01/valid.jsonl" --report "$V/review-01/report.jsonl"
```

Use at least five distinct approved pairs for a pipeline check. Export
validates token lengths and reserves every fifth prompt in hash order.
Keep this snapshot fixed for the comparison. New exports can change the
split. For later cycles maintain a separate permanent benchmark that has
never entered training. For 8B use the distributed launch and --allow-8b
for fine-tuning and comparison as described in [the engine guide](ENGINE.md).
Ensure there is at least one full global batch of training records.

The report recommends human review only when assistant-token loss decreases
and accuracy does not fall on matching validation data. No model is promoted
automatically. Inspect real answers, regressions and resource use before
[exporting](WORKFLOWS.md) a candidate. Retain the baseline for rollback.

## Deferred validation

Run python -m unittest -v test_extras and the existing suites later.
Check web failure handling, source attribution, cancellation, image output,
and the complete pilot cycle. These checks cannot support an Opus or Astra
score. A comparative target requires fixed reference versions, identical
tasks and tool access, blinded grading, and separately measured latency and
cost. No comparative results exist.
