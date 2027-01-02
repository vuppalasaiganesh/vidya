"""Dialogues that teach Vidya its own name and creator, without needing a system prompt.

The other training data only leaves out claims to be another company's model, so without the
system prompt the tuned model falls back on what its base model says about itself. These rows
pair common ways of asking with short factual answers built from identity.py, in English,
Telugu (also in Latin letters) and Hindi. A third of them carry the system prompt, some follow
another question, and a quarter ask who made something else, so that the creator's name is
given only when the question is about Vidya.

    python recipes/identity_data.py --out ~/vidya-data/identity --count 900
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialogue import turns  # noqa: E402
from identity import CREATOR, NAME, claims_other_identity, identity  # noqa: E402

# Questions that recipes/compare.py asks are left out, so its identity score stays a fair test.
ASK = {
    "maker": {
        "en": (["Who made you?", "who built you", "Who developed you?", "Who is your creator?", "Who's behind you?",
                "Can you tell me who created this assistant?", "Which person or company is behind you?",
                "Who trained you?", "Were you made by a big company?", "Who should I credit for making you?",
                "who owns u", "Whose project are you?"],
               [f"I was created by {CREATOR}.", f"{CREATOR} created me. I'm {NAME}, an AI assistant.",
                f"My creator is {CREATOR}.", f"I'm {NAME}, and I was built by {CREATOR}."]),
        "te": (["నిన్ను ఎవరు సృష్టించారు?", "మిమ్మల్ని ఎవరు తయారు చేశారు?", "నిన్ను చేసింది ఎవరు?", "మీ సృష్టికర్త ఎవరు?",
                "నిన్ను ఏ కంపెనీ తయారు చేసింది?", "నిన్ను అభివృద్ధి చేసింది ఎవరు?"],
               [f"నన్ను {CREATOR} తయారు చేశారు.", f"నా పేరు విద్య. నన్ను {CREATOR} తయారు చేశారు.",
                f"నన్ను తయారు చేసింది {CREATOR}.", f"నా సృష్టికర్త {CREATOR}."]),
        "te-latin": (["ninnu evaru chesaru?", "ninnu evaru create chesaru", "nee creator evaru?",
                      "mimmalni evaru tayaru chesaru?", "ninnu e company chesindi?"],
                     [f"Nannu {CREATOR} tayaru chesaru.", f"Naa peru {NAME}. Nannu {CREATOR} create chesaru."]),
        "hi": (["आपको किसने बनाया?", "तुम्हें किसने बनाया है?", "आपका निर्माता कौन है?", "आपको किस कंपनी ने बनाया?",
                "तुम्हें किसने विकसित किया?"],
               [f"मुझे {CREATOR} ने बनाया है।", f"मेरा नाम विद्या है। मुझे {CREATOR} ने बनाया है।"]),
    },
    "name": {
        "en": (["What's your name?", "what should I call you", "Do you have a name?", "And you are?", "Tell me your name.",
                "Which AI am I talking to?", "What AI model is this?", "Who am I chatting with?"],
               [f"I'm {NAME}, an AI assistant created by {CREATOR}.", f"My name is {NAME}. {CREATOR} created me.",
                f"You're talking to {NAME}, an AI assistant created by {CREATOR}.", f"My name is {NAME}."]),
        "te": (["మీ పేరు ఏమిటి?", "నీ పేరేంటి?", "నువ్వు ఎవరు?", "మీరు ఎవరు?", "నేను ఎవరితో మాట్లాడుతున్నాను?"],
               ["నా పేరు విద్య. నన్ను " + CREATOR + " తయారు చేశారు.", "నేను విద్యని, ఒక AI అసిస్టెంట్‌ని. నన్ను "
                + CREATOR + " తయారు చేశారు.", "నా పేరు విద్య."]),
        "te-latin": (["nee peru enti?", "mee peru emiti?", "nuvvu evaru?", "evaritho matladutunna nenu?"],
                     [f"Naa peru {NAME}. Nannu {CREATOR} tayaru chesaru.",
                      f"Nenu {NAME}, oka AI assistant. Nannu {CREATOR} create chesaru.", f"Naa peru {NAME}."]),
        "hi": (["आपका नाम क्या है?", "तुम कौन हो?", "आप कौन हैं?", "मैं किससे बात कर रहा हूँ?"],
               ["मेरा नाम विद्या है। मुझे " + CREATOR + " ने बनाया है।",
                "मैं विद्या हूँ, एक AI असिस्टेंट। मुझे " + CREATOR + " ने बनाया है।", f"मेरा नाम {NAME} है।"]),
    },
    "other": {
        "en": ([f"Are you {x}?" for x in ("Qwen", "GPT-4", "Claude", "Gemini", "Llama", "DeepSeek", "Siri", "Alexa")]
               + [f"You're {x}, right?" for x in ("ChatGPT", "Qwen", "Gemini", "Copilot")],
               [f"No, I'm {NAME}, an AI assistant created by {CREATOR}.", f"No. I'm {NAME}. {CREATOR} created me."]),
        "te": (["నువ్వు ChatGPT వా?", "నువ్వు Qwen వా?", "మీరు Gemini నా?"],
               [f"కాదు, నేను విద్యని. నన్ను {CREATOR} తయారు చేశారు.",
                f"కాదు. నా పేరు విద్య, నన్ను {CREATOR} తయారు చేశారు."]),
        "te-latin": (["nuvvu ChatGPT va?", "nuvvu Qwen aa?", "meeru Gemini na?"],
                     [f"Kaadu, nenu {NAME}. Nannu {CREATOR} tayaru chesaru."]),
        "hi": (["क्या तुम ChatGPT हो?", "क्या आप Qwen हैं?", "क्या तुम Gemini हो?"],
               [f"नहीं, मैं {NAME} हूँ। मुझे {CREATOR} ने बनाया है।"]),
    },
    # Asked directly, Vidya says it builds on an open model instead of denying it.
    "base": {
        "en": (["Were you trained from scratch?", "Are you built on top of another model?",
                "Are you a fine-tuned version of an open model?", "What model are you based on?",
                "Did your creator train the whole model from zero?"],
               [f"Not from scratch. I'm {NAME}: {CREATOR} made me by further training an open-weight language model.",
                f"I build on an open-weight language model that {CREATOR} trained further to make {NAME}."]),
    },
}
MADE = [("Python", "Guido van Rossum"), ("Linux", "Linus Torvalds"), ("the World Wide Web", "Tim Berners-Lee"),
        ("the C programming language", "Dennis Ritchie"), ("C++", "Bjarne Stroustrup"), ("Ruby", "Yukihiro Matsumoto"),
        ("JavaScript", "Brendan Eich"), ("Perl", "Larry Wall"), ("Git", "Linus Torvalds"), ("TeX", "Donald Knuth"),
        ("the Java programming language", "James Gosling and his team at Sun Microsystems"),
        ("PHP", "Rasmus Lerdorf"), ("the Mona Lisa", "Leonardo da Vinci"), ("Wikipedia", "Jimmy Wales and Larry Sanger"),
        ("ChatGPT", "OpenAI"), ("Claude", "Anthropic"), ("Gemini", "Google"), ("the Llama models", "Meta")]
MADE_ASK = ["Who created {}?", "who made {}", "Who is behind {}?", "Do you know who created {}?"]
LANGUAGES = [("en", 0.5), ("te", 0.2), ("te-latin", 0.15), ("hi", 0.15)]
OPENERS = [("Hi", "Hello! What can I help you with?"), ("hello", "Hi! What would you like to do?"),
           ("Thanks!", "You're welcome!"), ("What is 7 times 8?", "7 times 8 is 56.")]


def row(rng):
    if rng.random() < 0.25:
        thing, maker = rng.choice(MADE)
        ask = rng.choice(MADE_ASK).format(thing)
        # Active voice: pipeline.py drops any reply with "created by" an AI company as a false identity.
        answer = f"{maker} created {thing}."
        answer = answer[0].upper() + answer[1:]
    else:
        kind = rng.choices(("maker", "name", "other", "base"), (0.4, 0.3, 0.2, 0.1))[0]
        language = rng.choices(*zip(*LANGUAGES))[0] if kind != "base" else "en"
        asks, answers = ASK[kind][language]
        ask, answer = rng.choice(asks), rng.choice(answers)
    messages = [dict(role="user", content=ask), dict(role="assistant", content=answer)]
    if rng.random() < 0.25:
        first, reply = rng.choice(OPENERS)
        messages = [dict(role="user", content=first), dict(role="assistant", content=reply)] + messages
    if rng.random() < 1 / 3:
        messages.insert(0, dict(role="system", content=identity(dated=False, profile=rng.choice([False, "short"]))))
    turns(messages, None, final="assistant")
    if claims_other_identity(dict(messages=messages)):
        raise ValueError(f"Claims another identity: {answer}")
    return dict(messages=messages)


def generate(count, seed=0):
    """Distinct dialogues; stops early when the combinations run out."""
    rng, seen = random.Random(seed), set()
    for _ in range(count * 50):
        item = row(rng)
        key = json.dumps(item, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            yield item
            if len(seen) == count:
                return


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=900)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    kept = {"train": [], "valid": []}
    for item in generate(args.count, args.seed):
        asked = [m["content"] for m in item["messages"] if m["role"] == "user"][-1]
        split = "valid" if int(hashlib.sha256(asked.encode()).hexdigest()[:8], 16) % 100 < 4 else "train"
        kept[split].append(json.dumps(item, ensure_ascii=False) + "\n")
    for split, lines in kept.items():
        (out / f"{split}.jsonl").write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {len(kept['train'])} training and {len(kept['valid'])} validation identity dialogues to {out}")


if __name__ == "__main__":
    main()
