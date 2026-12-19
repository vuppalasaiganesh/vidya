"""Prompt intelligence, visual quality analysis, and 12-second story-consistent video director.

Three cooperating stages that run offline (with optional LLM `brain` and VLM `media`):

1. **Prompt intelligence (`analyze_prompt`, `polish_text`)**: identifies and fixes
   spelling mistakes, shifted word boundaries (`an dunderstanding` -> `and understanding`),
   duplicate words, article agreement (`a`/`an`), contractions, subject-verb slips, and
   wording issues while preserving code spans, URLs, and file paths untouched.
2. **Visual understanding & closed-loop QA (`build_visual_spec`, `analyze_image`)**:
   parses subject, style, lighting, setting, and camera intent; produces non-clashing
   prompts and tailored negative prompts; and scores generated images using fast perceptual
   metrics (exposure, contrast, sharpness, saturation) plus optional VLM critique.
3. **12-second story-consistent video director (`plan_story`, `match_color_palette`,
   `blend_frames`)**: breaks 1-12 second requests into coherent 1-3 shot story arcs with
   locked character, environment, and style anchors, palette harmonization, and smooth
   crossfade transitions.

    python director.py fix "maintianing story an dunderstanding powerfull engine"
    python director.py image "a cinamatic portriat of a astronaut in a forrest"
    python director.py story "a red fox crossing a snowy stream under northern lights" --seconds 12
"""
import argparse
import hashlib
from io import BytesIO
import json
import math
import re
import threading

import numpy as np

MAX_VIDEO_SECONDS = 12

# Curated high-frequency general + visual/audio/video typo dictionary (lowercase keys).
TYPOS = {
    "maintianing": "maintaining", "maintian": "maintain", "maintaning": "maintaining",
    "powerfull": "powerful", "beautifull": "beautiful", "carefull": "careful",
    "usefull": "useful", "successfull": "successful", "colorfull": "colorful",
    "peacefull": "peaceful", "wonderfull": "wonderful", "helpfull": "helpful",
    "pelling": "spelling", "speling": "spelling", "spellng": "spelling",
    "grammer": "grammar", "gramar": "grammar", "gramer": "grammar",
    "wordng": "wording", "identfy": "identify", "indentify": "identify",
    "intelligance": "intelligence", "inteligence": "intelligence", "inteligent": "intelligent",
    "imporve": "improve", "improv": "improve", "improvment": "improvement",
    "recieve": "receive", "seperate": "separate", "definately": "definitely",
    "definitly": "definitely", "occured": "occurred", "untill": "until",
    "wierd": "weird", "thier": "their", "teh": "the", "adn": "and", "taht": "that",
    "wiht": "with", "becuase": "because", "becasue": "because", "togather": "together",
    "diffrent": "different", "mistaks": "mistakes", "mistaek": "mistake",
    "sentance": "sentence", "langauge": "language", "knwoledge": "knowledge",
    "understaning": "understanding", "undestanding": "understanding",
    "analyzng": "analyzing", "analizing": "analyzing",
    "suporting": "supporting", "suport": "support", "generat": "generate",
    "generaton": "generation", "genration": "generation", "engien": "engine",
    "engne": "engine", "propmt": "prompt", "promtp": "prompt", "promts": "prompts",
    "propmts": "prompts", "isues": "issues", "issuse": "issues", "thos": "those",
    "alway": "always", "realy": "really", "verry": "very", "quik": "quick",
    "quikly": "quickly", "fastly": "quickly", "efficiant": "efficient",
    "efficent": "efficient", "performace": "performance", "qualty": "quality",
    "qulity": "quality", "acurate": "accurate", "accurat": "accurate",
    "explian": "explain", "summery": "summary", "sumary": "summary",
    "documnet": "document", "fucntion": "function", "funtion": "function",
    "algoritm": "algorithm", "caluclate": "calculate", "calculat": "calculate",
    "resarch": "research", "reserach": "research", "anser": "answer",
    "quesiton": "question", "queston": "question", "probem": "problem",
    "problme": "problem", "soluton": "solution", "correcton": "correction",
    # Visual, cinematic, audio & video domain typos
    "cinamatic": "cinematic", "cinimatic": "cinematic", "cinematc": "cinematic",
    "cinimatography": "cinematography", "photorelistic": "photorealistic",
    "photorealstic": "photorealistic", "realstic": "realistic", "relastic": "realistic",
    "mountians": "mountains", "mountian": "mountain", "muntain": "mountain",
    "muntains": "mountains", "portriat": "portrait", "potrait": "portrait",
    "backround": "background", "backgroud": "background", "bakground": "background",
    "charachter": "character", "charactor": "character", "charcter": "character",
    "charecter": "character", "enviroment": "environment", "environmnt": "environment",
    "liteing": "lighting", "ligthing": "lighting", "lightng": "lighting",
    "consistancy": "consistency", "consistant": "consistent", "consitent": "consistent",
    "coherant": "coherent", "coherance": "coherence", "narative": "narrative",
    "stroy": "story", "stry": "story", "stroyboard": "storyboard",
    "vedio": "video", "vidoe": "video", "vedios": "videos", "vidoes": "videos",
    "imge": "image", "iamge": "image", "imags": "images", "imges": "images",
    "picutre": "picture", "pictue": "picture", "landscpe": "landscape",
    "landscap": "landscape", "sunrize": "sunrise", "sunst": "sunset",
    "forrest": "forest", "foerst": "forest", "ocen": "ocean", "ocena": "ocean",
    "galxy": "galaxy", "futurstic": "futuristic", "detialed": "detailed",
    "detaild": "detailed", "dramtic": "dramatic", "shadws": "shadows",
    "shaddow": "shadow", "camara": "camera", "camrea": "camera",
    "narrationn": "narration", "naraton": "narration", "voicover": "voiceover",
    "animaton": "animation", "animted": "animated", "ilustration": "illustration",
    "illustraton": "illustration", "watercolr": "watercolor", "paiting": "painting",
    "panting": "painting", "skethc": "sketch", "astroanut": "astronaut",
    "astronut": "astronaut", "cybrpunk": "cyberpunk", "refelction": "reflection",
    "reflecton": "reflection", "atmsphere": "atmosphere", "atmoshere": "atmosphere",
    "volumetic": "volumetric", "bokehh": "bokeh", "silhouete": "silhouette",
    "deepfke": "deepfake", "depfake": "deepfake",
}

FUSED_SPLITS = {
    "upto": "up to",
    "alot": "a lot",
    "infact": "in fact",
    "eachother": "each other",
    "aswell": "as well",
    "atleast": "at least",
    "infront": "in front",
}

CONTRACTIONS = {
    "im": "I'm", "ive": "I've", "dont": "don't", "doesnt": "doesn't",
    "didnt": "didn't", "cant": "can't", "wont": "won't", "isnt": "isn't",
    "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
    "couldnt": "couldn't", "shouldnt": "shouldn't", "wouldnt": "wouldn't",
    "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
}

EXPLICIT_SPLITS = {
    ("th", "e"): "the", ("wi", "th"): "with", ("fr", "om"): "from",
    ("wh", "en"): "when", ("wh", "at"): "what", ("th", "at"): "that",
    ("ta", "ke"): "take", ("ma", "ke"): "make", ("sh", "ow"): "show",
    ("vi", "deo"): "video", ("im", "age"): "image", ("au", "dio"): "audio",
    ("st", "ory"): "story", ("mo", "re"): "more",
}

# Core vocabulary for boundary-shift repair and unambiguous distance-1 typo checks.
_BASE_WORDS = """
a about above across act action add after again against age air all almost alone along already also
although always am amazing among an ancient and angle animal anime another answer any appear apple
are area around art artist as ask astronaut at atmosphere autumn away back background bad balance
balanced beach bear beautiful beauty because become before begin behind being below beside best
better between big bird black blue blurred blurry boat body book border both bright brilliant bring
broken brown build building burst but by calm camera can candle canyon car careful carry castle cat
cause cave center chair change character check child city clarity classic clean clear cliff close
closeup cloud clouds coast code coffee cold color colorful colors come comic composition computer
concept consistency consistent contrast control cool copper coral corner correct correction could
country course create creative crisp cross crossing crowd crystal cyber cyberpunk dark data dawn
day deep deepfake detail detailed details different digital dinosaur dramatic draw drawing dream
dress drift drop dusk dust dynamic each early earth east edge edit effect efficient electric
elephant emerald emotion end energy engine enhance environment epic error evening every exact
example eye eyes face fall family fantasy far fast feather feel field film final finally find fine
fire fireplace first fish fix flame flash flat flight float flower flowers fly flying fog follow
following food forest forever form frame frames free fresh friend from front frost frozen full
function future futuristic galaxy game garden gate gather gentle get giant girl give glass glow
glowing go gold golden good grammar grand grass great green grey ground group grow guard guide hair
half hall hand hands happy harbor hard hat have head hear heart heat heavy height help helpful hero
her high hill his history hold home horizon horse hot hour house how huge human ice idea identify
if illustrate illustration image images imagine improve improvement in indoor industrial info
information inner inside inspire intelligence intelligent into iron is island issue issues it its
jacket jewel journey joy jump jungle keep key keyframe kid kind king kitchen knight know knowledge
lake lamp land landscape language lantern large last late laugh lava leaf leaves left lens leopard
letter level library life light lighting lightning like line lion liquid list listen little live
local lock long look loop lost loud love low lush machine magic magical main maintain maintaining
make man many map marble marine market mask master match matter meadow mean media medium meet
melody melt memory metal meteor middle midnight might mild milk mind mirror mist misty mix model
modern moment moon moonlight more morning moss most motion mountain mountains mouse move movement
movie much music must mystery mystic narrow nation natural nature near nebula neck need neon nest
new next night noble noise none normal north northern nose not note nothing notice now number oak
object ocean of off office often oil old on once one only open orange orbit order other our out
outdoor outer outline over overall owl own pack page paint painted painter painting pair palace
pale palm pan panda paper park part pastel path pattern pause peace peaceful peak pearl people
perfect performance person perspective pet petal photo photograph photographic photorealistic
piano picture piece pine pink pixel place plain plan planet plant plastic plate play pleasant plot
poem point polar pond pool poor pop portrait pose position positive possible post pot power
powerful practice prairie prepare present pretty price pride primary prince princess print prism
problem process produce product profile program project prompt prompts proper protect proud public
pull pulse pumpkin pure purple push quality quarter queen question quick quickly quiet rabbit race
radiant rain rainbow raindrop rainforest raise range rapid rare ray rays reach read ready real
realism realistic really realm reason receive recent record red reed reef reflect reflection
reflections refresh region regular relax release remain remember render repair repeat reply report
request require research resolve rest resting result retro return reveal review rhythm rich ride
ridge right ring ripple rise rising river road roar robot rock rocket rocks rocky roll roof room
root rose rough round route royal ruin ruins run running rush rust rustic safe sail sailor sand
sapphire satin save say scale scene scenery scenes scenic school science screen script sea seal
search season seat second seconds secret see seed seek seem select self send sense sentence
separate serene series serious serve set setting settle seven several shade shadow shadows shake
shallow shape share sharp sheep sheer shelf shell shelter shift shimmer shine shining ship shirt
shoe shoot shop shore short shot shots should shoulder show shower shrine side sight sign signal
silence silent silk silver simple since sing single sit site sitting six size sketch sky skyline
sleep slide slight slow slowly small smart smile smoke smooth snow snowy so soft soil solar solid
some someone something sometimes somewhere song soon sound source south space spark sparkle speak
speaker special speech speed spell spelling sphere spider spill spin spirit splash splendid split
spoke spoken spot spray spread spring spruce square stage stain stair stairs stand standing star
starlight starry stars start state station statue stay steady steam steel steep stem step steps
still stone stood stop store storm stormy story storyboard straight strand strange stream street
strength stretch strike string strong structure studio study style stylized subject subtle success
successful such sudden summer summit sun sunlight sunrise sunset super support supporting sure
surface surge surprise surround swallow swamp swan sway sweep sweet swift swim swing swirl sword
symbol system table tail take tale tall tame tan target task taste tea teach team tear tech
technical technique tell temple ten tender tent term terrain texture than thank that the their
them theme then there these they thick thin thing things think third this thorn those though
thought thousand thread three thrill through throw thunder tide tidy tiger tight tile tilt timber
time timeline tiny tip title to today together told tone tongue too tool tools top topic torch
tornado total touch tough tour toward tower town trace track tracking trade tradition trail train
transfer transition translucent transparent travel treasure tree trees trend triangle trick trim
trip tropical trouble truck true truly trunk trust truth try tube tulip tumble tune tunnel turn
turquoise turtle twelve twenty twice twilight twin twist two type typical ultra umbrella under
understand understanding underwater uniform union unique unit universe university unless until
unusual up update upper urban urge use useful user usual valley value vapor variety various vast
vault vector velvet venture verb verify version very vessel vibrant video videos view village vine
vintage violet violin virtual visible vision visit visual vivid voice voiceover volcano volume
volumetric voyage wait wake walk walking wall walnut wander want warm warmth warn wash watch water
watercolor waterfall wave waves wax way we weak wealth wear weather weave web wedding week weigh
weight weird welcome well west western wet whale what wheat wheel when where whether which while
whisper white who whole why wide width wild wildlife will willow win wind window wing wings winter
wire wise wish wistful with within without wolf woman women wonder wonderful wood wooden woods
wool word wording words work world worn worry worth would wrap wreath write writer written wrong
yard yarn year yellow yes yet yield yoga young youth zebra zenith zero zone zoom
affect ambient angel angels angle angles arid cactus camel cameras captions cinematic crimson cyan
desert dessert dunes effect graphics grayscale greyscale lens lenses loose lose macro meditative
monochrome montage noir oasis panoramic photorealistic quiet quite sahara saliency soundtrack
sprint subtitles textures timelapse vertical widescreen
""".split()

VOCAB = frozenset(_BASE_WORDS) | frozenset(TYPOS.values())
_DOMAIN_PRIOR = {
    w: 2 for w in (
        "cinematic", "photorealistic", "consistency", "consistent", "environment", "understanding",
        "maintaining", "portrait", "mountain", "mountains", "lighting", "narration", "character",
        "background", "spelling", "grammar", "wording", "powerful", "graphics", "photograph",
        "illustration", "animation", "waterfall", "landscape", "atmosphere", "reflection",
        "silhouette", "storyboard", "watercolor", "astronaut", "cyberpunk", "volumetric",
        "intelligent", "intelligence", "efficient", "quality", "resolution", "transition",
    )
}
VOWEL_A_EXCEPTIONS = re.compile(r"^(?:uni[a-z]*|use[a-z]*|util[a-z]*|euro[a-z]*|one|once|u[bcdfghjklmnpqrstvwxyz][aeiou])", re.I)
SILENT_H = re.compile(r"^(?:hour|honest|honor|honour|heir)", re.I)
STOPWORDS = frozenset({"a", "an", "and", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "is", "are", "was", "were", "be", "or", "it", "this", "that"})
PROTECTED_RX = re.compile(
    r"```[\s\S]*?```|`[^`\n]+`|https?://\S+|(?:~|\.{1,2})?/[\w./-]+|\b[\w.-]+\.(?:py|js|ts|json|md|png|jpg|jpeg|webp|mp4|wav|aiff|pdf|txt|sh|yml|yaml)\b"
)

STYLE_MAP = {
    "watercolor": "watercolor painting",
    "watercolour": "watercolor painting",
    "oil painting": "oil painting",
    "acrylic": "acrylic painting",
    "anime": "anime illustration",
    "manga": "manga illustration",
    "pixel art": "pixel art",
    "sketch": "pencil sketch",
    "charcoal": "charcoal drawing",
    "3d render": "3D render",
    "isometric": "isometric 3D illustration",
    "vector": "clean vector illustration",
    "cyberpunk": "cinematic cyberpunk film still",
    "cinematic": "cinematic film still",
    "photorealistic": "photorealistic photograph",
    "photograph": "photorealistic photograph",
    "editorial": "editorial photography",
    "fantasy": "detailed fantasy digital painting",
}
LIGHTING_TERMS = (
    "golden hour", "sunrise", "sunset", "twilight", "moonlight", "northern lights", "aurora",
    "neon", "candlelight", "studio lighting", "softbox", "backlit", "dramatic lighting",
    "volumetric lighting", "overcast", "sunlight", "starlight", "bioluminescent", "rim lighting",
)
CAMERA_TERMS = (
    "wide shot", "establishing shot", "close-up", "closeup", "macro", "aerial", "drone",
    "portrait", "medium shot", "tracking shot", "low angle", "top-down", "35mm", "85mm", "bokeh",
)
CHARACTER_TERMS = re.compile(
    r"\b(person|woman|man|boy|girl|child|portrait|face|character|knight|astronaut|explorer|"
    r"hero|warrior|wizard|robot|fox|cat|dog|wolf|owl|lion|tiger|bear|horse|dragon|bird|panda|deer)\b",
    re.I,
)


def _match_case(src, dst):
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def _is_known_word(word):
    """True if lowercase `word` is in VOCAB or a regular English inflection of a VOCAB stem."""
    if word in VOCAB:
        return True
    n = len(word)
    if n >= 4 and word.endswith("s") and not word.endswith("ss") and word[:-1] in VOCAB:
        return True
    if n >= 5 and word.endswith("es") and (word[:-2] in VOCAB or word[:-1] in VOCAB):
        return True
    if n >= 5 and word.endswith("ies") and (word[:-3] + "y") in VOCAB:
        return True
    if n >= 5 and word.endswith("ed"):
        if word[:-2] in VOCAB or word[:-1] in VOCAB:
            return True
        if n >= 6 and word[-3] == word[-4] and word[:-3] in VOCAB:
            return True
    if n >= 6 and word.endswith("ing"):
        if word[:-3] in VOCAB or (word[:-3] + "e") in VOCAB:
            return True
        if n >= 7 and word[-4] == word[-5] and word[:-4] in VOCAB:
            return True
    if n >= 5 and word.endswith("ly") and word[:-2] in VOCAB:
        return True
    if n >= 5 and word.endswith("er") and (word[:-2] in VOCAB or word[:-1] in VOCAB):
        return True
    if n >= 6 and word.endswith("est") and (word[:-3] in VOCAB or word[:-2] in VOCAB):
        return True
    return False


def _phonetic_key(word):
    """Lightweight consonant skeleton for phonetic typo recall (e.g. 'grafics' -> 'graphics')."""
    s = word.lower()
    s = s.replace("igh", "i").replace("ph", "f").replace("ck", "k").replace("qu", "kw")
    s = s.replace("tion", "shn").replace("sion", "shn").replace("x", "ks")
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k").replace("gh", "")
    s = re.sub(r"(.)\1+", r"\1", s)
    if not s:
        return ""
    return s[0] + re.sub(r"[aeiouy]", "", s[1:])


def _dl_distance(a, b, max_dist=2):
    """Bounded Optimal String Alignment / Damerau-Levenshtein distance with early cutoff."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev = prev, curr
    return prev[lb]


def _word_deletes(word, depth=1):
    out = set()
    layer = {word}
    for _ in range(depth):
        nxt = set()
        for item in layer:
            if len(item) <= 3:
                continue
            for i in range(len(item)):
                d = item[:i] + item[i + 1:]
                if d not in out:
                    out.add(d)
                    nxt.add(d)
        layer = nxt
    return out


_SYMSPELL_DELETES = {}
_PHONETIC_INDEX = {}
for _w in VOCAB:
    if len(_w) >= 5:
        _SYMSPELL_DELETES.setdefault(_w, set()).add(_w)
        for _d in _word_deletes(_w, depth=2 if len(_w) >= 7 else 1):
            _SYMSPELL_DELETES.setdefault(_d, set()).add(_w)
        _pk = _phonetic_key(_w)
        if len(_pk) >= 3:
            _PHONETIC_INDEX.setdefault(_pk, []).append(_w)


def _pick_best_candidate(word, hits, allow_priority=True):
    if len(hits) == 1:
        return hits[0]
    if not hits:
        return None
    anchored = [c for c in hits if c[0] == word[0] and c[-1] == word[-1]]
    if len(anchored) == 1:
        return anchored[0]
    if allow_priority:
        scored = sorted(
            ((_DOMAIN_PRIOR.get(c, 1), 1 if c[0] == word[0] else 0, 1 if c[-1] == word[-1] else 0, c) for c in hits),
            reverse=True,
        )
        if scored[0][:3] > scored[1][:3]:
            return scored[0][3]
    return None


def _fuzzy_vocab_fix(word):
    """SymSpell + phonetic Damerau-Levenshtein repair for unknown lowercase words (dist 1-2)."""
    if len(word) < 5 or len(word) > 20 or not word.islower() or not word.isalpha() or _is_known_word(word):
        return None
    max_d = 2 if len(word) >= 7 else 1
    cands = set()
    if word in _SYMSPELL_DELETES:
        cands.update(_SYMSPELL_DELETES[word])
    for d in _word_deletes(word, depth=max_d):
        if d in _SYMSPELL_DELETES:
            cands.update(_SYMSPELL_DELETES[d])
    pk = _phonetic_key(word)
    if len(pk) >= 3:
        cands.update(_PHONETIC_INDEX.get(pk, ()))

    d1, d2 = [], []
    for cand in cands:
        dist = _dl_distance(word, cand, max_dist=max_d)
        if dist == 1:
            d1.append(cand)
        elif dist == 2 and max_d == 2:
            if _phonetic_key(cand) == pk or (cand[0] == word[0] and cand in _DOMAIN_PRIOR):
                d2.append(cand)
    if d1:
        return _pick_best_candidate(word, d1, allow_priority=(len(word) >= 6))
    if d2:
        return _pick_best_candidate(word, d2, allow_priority=True)
    return None


def _mask_spans(text):
    saved = []
    def repl(m):
        idx = len(saved)
        saved.append(m.group(0))
        return f"\x00SPAN{idx}\x00"
    return PROTECTED_RX.sub(repl, text), saved


def _unmask_spans(text, saved):
    for idx, val in enumerate(saved):
        text = text.replace(f"\x00SPAN{idx}\x00", val)
    return text


def _fix_word_boundaries(text, fixes):
    """Repair shifted spaces ('an dunderstanding' -> 'and understanding') and fused/split words."""
    # 1. Split known fused words ('upto' -> 'up to', 'alot' -> 'a lot').
    def fused_sub(m):
        raw = m.group(0)
        low = raw.lower()
        if low in FUSED_SPLITS:
            rep = _match_case(raw, FUSED_SPLITS[low])
            fixes.append(dict(wrong=raw, right=rep, kind="word_split"))
            return rep
        return raw
    text = re.sub(r"\b(" + "|".join(FUSED_SPLITS) + r")\b", fused_sub, text, flags=re.I)

    # 2. Repair shifted-space pairs like 'an dunderstanding' -> 'and understanding'.
    # Inspect every adjacent pair (sliding window, not non-overlapping regex pairs).
    tok_rx = re.compile(r"[a-z]{1,16}")
    changed = True
    passes = 0
    while changed and passes < 4:
        changed = False
        passes += 1
        tokens = list(tok_rx.finditer(text))
        out, pos, idx = [], 0, 0
        while idx + 1 < len(tokens):
            m1, m2 = tokens[idx], tokens[idx + 1]
            # Only inspect adjacent lowercase words separated by a single space and bounded by word edges.
            if (
                text[m1.end():m2.start()] != " "
                or (m1.start() > 0 and text[m1.start() - 1].isalnum())
                or (m2.end() < len(text) and text[m2.end()].isalnum())
            ):
                idx += 1
                continue
            w1, w2 = m1.group(0), m2.group(0)
            rep = None
            if (w1, w2) in EXPLICIT_SPLITS:
                rep = EXPLICIT_SPLITS[(w1, w2)]
            elif w2 not in VOCAB and w2 not in TYPOS and len(w1) <= 12 and len(w2) >= 2:
                a, b = w1 + w2[0], w2[1:]
                if a in VOCAB and (b in VOCAB or b in TYPOS):
                    rep = f"{a} {TYPOS.get(b, b)}"
                elif w1 not in STOPWORDS and w2 not in STOPWORDS and (w1 + w2) in VOCAB:
                    rep = w1 + w2
            elif w1 not in VOCAB and w1 not in TYPOS and 3 <= len(w1) <= 12:
                a, b = w1[:-1], w1[-1] + w2
                if a in VOCAB and (b in VOCAB or b in TYPOS):
                    rep = f"{a} {TYPOS.get(b, b)}"
            if rep is not None:
                out.append(text[pos:m1.start()])
                out.append(rep)
                pos = m2.end()
                fixes.append(dict(wrong=f"{w1} {w2}", right=rep, kind="word_split"))
                changed = True
                idx += 2
            else:
                idx += 1
        out.append(text[pos:])
        text = "".join(out)
    return text


def _fix_spelling(text, fixes):
    def word_sub(m):
        raw = m.group(0)
        low = raw.lower()
        if low in CONTRACTIONS:
            rep = CONTRACTIONS[low] if low in ("im", "ive") else _match_case(raw, CONTRACTIONS[low])
            fixes.append(dict(wrong=raw, right=rep, kind="grammar"))
            return rep
        if low in TYPOS:
            rep = _match_case(raw, TYPOS[low])
            fixes.append(dict(wrong=raw, right=rep, kind="spelling"))
            return rep
        # Squeeze 3+ repeated letters ('coooool' -> 'cool', 'beeeeautiful' -> 'beautiful').
        if re.search(r"([a-z])\1\1", low):
            for cand in (re.sub(r"([a-z])\1{2,}", r"\1\1", low), re.sub(r"([a-z])\1{2,}", r"\1", low)):
                if cand in VOCAB or cand in TYPOS:
                    target = TYPOS.get(cand, cand)
                    rep = _match_case(raw, target)
                    fixes.append(dict(wrong=raw, right=rep, kind="spelling"))
                    return rep
        # Unambiguous edit-distance-1 fallback on all-lowercase words >= 6 chars.
        fuzzy = _fuzzy_vocab_fix(raw)
        if fuzzy:
            fixes.append(dict(wrong=raw, right=fuzzy, kind="spelling"))
            return fuzzy
        return raw

    return re.sub(r"\b[A-Za-z]{2,20}\b", word_sub, text)


def _fix_contextual_confusables(text, fixes):
    """Disambiguate real-word homophones and visual/grammar confusables in context."""
    rules = [
        (r"\b(low|high|wide|camera|dutch|dramatic|aerial|overhead|tilted)\s+angel(s?)\b",
         lambda m: f"{m.group(1)} {_match_case('angel', 'angle')}{m.group(2)}", "confusable"),
        (r"\bdessert\s+(dunes|sand|sands|oasis|sun|storm|wind|horizon|landscape|nomad)\b",
         lambda m: f"{_match_case(m.group(0).split()[0], 'desert')} {m.group(1)}", "confusable"),
        (r"\b(camel|camels|sahara|dunes|oasis|cactus)\b([^.!?\n]{0,40}?)\bdessert\b",
         lambda m: f"{m.group(1)}{m.group(2)}desert", "confusable"),
        (r"\b(walk(?:s|ed|ing)?|run(?:s|ning)?|ran|fly(?:ing)?|flew|mov(?:e|es|ed|ing)|pass(?:es|ed|ing)?|go(?:es|ing)?|went|look(?:s|ed|ing)?|shin(?:e|es|ing)|travel(?:s|ed|ing)?|cross(?:es|ed|ing)?|drift(?:s|ed|ing)?)\s+throw\s+(the|a|an|his|her|its|their|our)\b",
         lambda m: f"{m.group(1)} through {m.group(2)}", "confusable"),
        (r"\b(a|an|the|very|so)\s+quite\s+(forest|room|night|lake|morning|evening|village|place|street|valley|meadow|ocean|library|dawn|dusk|moment|scene)\b",
         lambda m: f"{m.group(1)} quiet {m.group(2)}", "confusable"),
        (r"\b(their)\s+(is|are|was|were)\b",
         lambda m: f"{_match_case(m.group(1), 'there')} {m.group(2)}", "confusable"),
        (r"\b(there)\s+(going|running|walking|flying|playing|standing|sitting|coming|trying|making|building|dancing)\b",
         lambda m: _match_case(m.group(1), "they're") + " " + m.group(2), "confusable"),
        (r"\b(in|into|inside|from|with|at|around|across|through|under|over)\s+there\s+(house|home|eyes|hands|world|forest|habitat|fur|coat|path|way|journey|own|room|city|village|camp|nest)\b",
         lambda m: f"{m.group(1)} their {m.group(2)}", "confusable"),
        (r"\b(your)\s+(going|welcome|right|wrong|looking|asking|making|watching|ready)\b",
         lambda m: _match_case(m.group(1), "you're") + " " + m.group(2), "confusable"),
        (r"\b(its)\s+(a|an|going|been)\b",
         lambda m: _match_case(m.group(1), "it's") + " " + m.group(2), "confusable"),
        (r"\b(wagging|shaking|raising|spreading|flapping|lifting|lowering|in|on|under|with|into|from)\s+it's\s+(tail|wings|head|paws|fur|eyes|back|shadow|light|mouth|beak|claws|ears|place|own|side|surface|core)\b",
         lambda m: f"{m.group(1)} its {m.group(2)}", "confusable"),
        (r"\b(more|less|brighter|darker|bigger|smaller|faster|slower|better|worse|higher|lower|closer|farther|further|sharper|clearer|stronger|larger|shorter|longer|taller|wider|deeper|rather|other)\s+then\b",
         lambda m: f"{m.group(1)} than", "confusable"),
        (r"\b(way|much|far)\s+to\s+(dark|bright|blurry|fast|slow|big|small|long|short|loud|quiet|far|close|many|much|high|low|hard|soft|heavy)\b",
         lambda m: f"{m.group(1)} too {m.group(2)}", "confusable"),
        (r"\b(should|could|would|must|might)\s+of\b",
         lambda m: f"{m.group(1)} have", "grammar"),
    ]
    for pat, fn, kind in rules:
        def repl(m, _fn=fn, _kind=kind):
            fixed = _fn(m)
            if fixed != m.group(0):
                fixes.append(dict(wrong=m.group(0), right=fixed, kind=_kind))
            return fixed
        text = re.sub(pat, repl, text, flags=re.I)
    return text


def _detect_prompt_conflicts(text):
    """Detect contradictory visual or style directives in a prompt."""
    low = text.lower()
    checks = [
        (("watercolor", "watercolour"), ("photorealistic", "photograph"),
         "style conflict: watercolor vs photorealistic"),
        (("pixel art",), ("photorealistic", "photograph"),
         "style conflict: pixel art vs photorealistic"),
        (("midnight", "pitch dark", "pitch-black"), ("midday sun", "bright noon", "noon sunlight"),
         "lighting conflict: midnight darkness vs bright midday sun"),
        (("macro", "extreme close-up"), ("wide aerial", "establishing wide shot"),
         "camera conflict: macro close-up vs wide aerial shot"),
        (("monochrome", "black and white", "grayscale", "greyscale"), ("vibrant rainbow", "neon colorful", "rainbow colors"),
         "color conflict: monochrome vs vibrant rainbow colors"),
    ]
    found = []
    for left, right, label in checks:
        if any(a in low for a in left) and any(b in low for b in right):
            found.append(label)
    return found


def _fix_grammar_and_wording(text, fixes):
    # Contextual homophone & confusable repair first so subsequent subject-verb / article rules see clean words.
    text = _fix_contextual_confusables(text, fixes)

    # Standalone lowercase 'i' -> 'I'
    def fix_i(m):
        fixes.append(dict(wrong="i", right="I", kind="grammar"))
        return "I"
    text = re.sub(r"(?<!['’])\bi\b(?!['’])", fix_i, text)

    # Duplicate consecutive short words ('the the' -> 'the')
    def dedup(m):
        fixes.append(dict(wrong=m.group(0), right=m.group(1), kind="wording"))
        return m.group(1)
    text = re.sub(r"\b(the|a|an|and|in|on|at|to|for|of|with|is|are|it)\s+\1\b", dedup, text, flags=re.I)

    # Subject-verb slips
    sv_rules = [
        (r"\b(they|we|you)\s+was\b", r"\1 were"),
        (r"\b(he|she|it)\s+don't\b", r"\1 doesn't"),
        (r"\b(videos|images|prompts|shots|frames)\s+is\b", r"\1 are"),
        (r"\bthere\s+is\s+(many|several|multiple)\b", r"there are \1"),
    ]
    for pat, repl in sv_rules:
        def sv_sub(m, _repl=repl):
            fixed = re.sub(pat, _repl, m.group(0), flags=re.I)
            if fixed != m.group(0):
                fixes.append(dict(wrong=m.group(0), right=fixed, kind="grammar"))
            return fixed
        text = re.sub(pat, sv_sub, text, flags=re.I)

    # Article agreement: 'a' vs 'an'
    def fix_a_to_an(m):
        art, nxt = m.group(1), m.group(2)
        if VOWEL_A_EXCEPTIONS.match(nxt):
            return m.group(0)
        new_art = "An" if art[:1].isupper() else "an"
        rep = f"{new_art} {nxt}"
        fixes.append(dict(wrong=m.group(0), right=rep, kind="grammar"))
        return rep
    text = re.sub(r"\b(a)\s+([aeiou][a-z]+)\b", fix_a_to_an, text, flags=re.I)

    def fix_silent_h(m):
        art, nxt = m.group(1), m.group(2)
        new_art = "An" if art[:1].isupper() else "an"
        rep = f"{new_art} {nxt}"
        fixes.append(dict(wrong=m.group(0), right=rep, kind="grammar"))
        return rep
    text = re.sub(r"\b(a)\s+(hour|honest|honor|honour|heir)\b", fix_silent_h, text, flags=re.I)

    def fix_an_to_a(m):
        art, nxt = m.group(1), m.group(2)
        if SILENT_H.match(nxt):
            return m.group(0)
        new_art = "A" if art[:1].isupper() else "a"
        rep = f"{new_art} {nxt}"
        fixes.append(dict(wrong=m.group(0), right=rep, kind="grammar"))
        return rep
    text = re.sub(r"\b(an)\s+([bcdfghjklmnpqrstvwxyz][a-z]+)\b", fix_an_to_a, text, flags=re.I)

    # Spacing & punctuation cleanup
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text


def _brain_polish(brain, text, mode="general"):
    """Optional Tier-2 LLM refinement when a local Vidya brain is available."""
    if brain is None or not text or len(text) > 1500:
        return None
    try:
        from team import first_json
        system = (
            "Fix spelling, grammar, and awkward wording in the user's prompt while keeping the exact meaning. "
            'Reply with JSON only: {"corrected": "..."}.'
        )
        content, _, _ = brain.complete(
            [dict(role="system", content=system), dict(role="user", content=text)],
            [], threading.Event(),
        )
        obj = first_json(content or "", "{")
        if isinstance(obj, dict) and isinstance(obj.get("corrected"), str):
            cand = obj["corrected"].strip()
            if (cand and len(cand) <= max(len(text) * 2 + 80, 300)
                    and not any(tok in cand for tok in ("<eos>", "<tool_call>", "<think>"))):
                return cand
    except Exception:
        return None
    return None


def analyze_prompt(text, brain=None, mode="general"):
    """Identify and fix spelling, word-split, confusable, grammar, and wording issues in a user prompt."""
    raw = str(text or "").strip()
    if not raw:
        return dict(original="", corrected="", changed=False, fixes=[], confidence=1.0, conflicts=[], intent={})
    if raw.startswith("/"):
        return dict(original=raw, corrected=raw, changed=False, fixes=[], confidence=1.0, conflicts=[], intent={})

    masked, saved = _mask_spans(raw)
    fixes = []
    work = _fix_word_boundaries(masked, fixes)
    work = _fix_spelling(work, fixes)
    work = _fix_grammar_and_wording(work, fixes)
    corrected = _unmask_spans(work, saved)

    if brain is not None:
        llm_cand = _brain_polish(brain, corrected, mode=mode)
        if llm_cand and llm_cand != corrected:
            fixes.append(dict(wrong=corrected, right=llm_cand, kind="wording"))
            corrected = llm_cand

    conflicts = _detect_prompt_conflicts(corrected)
    confidence = round(max(0.55, 1.0 - 0.04 * len(fixes) - 0.12 * len(conflicts)), 3)
    intent = _extract_entities(corrected)
    return dict(
        original=raw,
        corrected=corrected,
        changed=(corrected != raw),
        fixes=fixes,
        confidence=confidence,
        conflicts=conflicts,
        intent=intent,
    )


def polish_text(text, brain=None):
    """Convenience helper returning (corrected_text, fixes)."""
    info = analyze_prompt(text, brain=brain, mode="general")
    return info["corrected"], info["fixes"]


# Visual understanding & closed-loop image quality analyzer ----------------------
COLOR_TERMS = (
    "red", "blue", "green", "emerald", "golden", "yellow", "orange", "purple",
    "violet", "pink", "cyan", "turquoise", "white", "black", "silver", "crimson",
)
ARTISTIC_STYLES = {
    "watercolor painting", "oil painting", "acrylic painting", "anime illustration",
    "manga illustration", "pixel art", "pencil sketch", "charcoal drawing",
    "clean vector illustration", "isometric 3D illustration",
}
ALLOWED_CAMERAS = (
    "zoom_in", "zoom_out", "pan_right", "pan_left",
    "tilt_up", "tilt_down", "dolly_diagonal", "static_breathe",
)


def _extract_entities(corrected):
    low = corrected.lower()
    style = None
    for key, label in STYLE_MAP.items():
        if key in low:
            style = label
            break
    lighting = next((term for term in LIGHTING_TERMS if term in low), None)
    camera = next((term for term in CAMERA_TERMS if term in low), None)
    is_char = bool(CHARACTER_TERMS.search(corrected))
    clauses = [c.strip(" ,.;") for c in re.split(r"\b(?:then|next|after that|finally|while)\b|[.;]", corrected, flags=re.I) if c.strip()]
    subject = clauses[0][:140] if clauses else corrected[:140]
    setting_m = re.search(r"\b(?:in|at|on|under|inside|over|through|across)\s+(?:a |an |the )?([^,.;]{3,60})", corrected, re.I)
    setting = setting_m.group(0).strip() if setting_m else ""

    colors = [c for c in COLOR_TERMS if re.search(rf"\b{c}\b", low)]
    is_monochrome = bool(re.search(r"\b(black and white|monochrome|grayscale|greyscale|noir)\b", low))

    spatial_layout = {}
    for side in ("left", "right"):
        for sm in re.finditer(rf"(?:^|(?:\band\b|\bwith\b|,|;|\bon the (?:left|right)\b))\s*([a-z0-9 ]{{2,36}}?)\s+on the {side}\b", low):
            phrase = sm.group(1).strip()
            spatial_layout[side] = dict(
                phrase=phrase,
                color=next((c for c in COLOR_TERMS if re.search(rf"\b{c}\b", phrase)), None),
            )

    if re.search(r"\b(vertical|tall|9:16|3:4|portrait orientation)\b", low):
        aspect_hint, rec_size = "portrait", (640, 896)
    elif re.search(r"\b(panoramic|ultrawide|widescreen|16:9|cinematic wide)\b", low):
        aspect_hint, rec_size = "landscape", (896, 512)
    else:
        aspect_hint, rec_size = "square", (768, 768)

    if re.search(r"\b(fast|action|chase|rapid|energetic|montage|burst|sprint)\b", low):
        pace = "fast"
    elif re.search(r"\b(serene|calm|slow|meditative|peaceful|gentle|still|ambient)\b", low):
        pace = "slow"
    else:
        pace = "cinematic"

    if re.search(r"\b(storm|dramatic|epic|thunder|fire|battle|volcano)\b", low):
        mood = "dramatic"
    elif re.search(r"\b(serene|peaceful|calm|quiet|gentle|meadow|zen)\b", low):
        mood = "serene"
    elif re.search(r"\b(fast|action|chase|sprint|neon|cyberpunk|burst)\b", low):
        mood = "energetic"
    elif re.search(r"\b(mystery|mystic|mist|fog|midnight|moonlight|aurora|northern lights)\b", low):
        mood = "mysterious"
    elif re.search(r"\b(sunrise|sunset|golden|warm|candlelight|autumn)\b", low):
        mood = "warm"
    else:
        mood = "neutral"

    return dict(
        subject=subject,
        style=style,
        lighting=lighting,
        setting=setting,
        camera=camera,
        is_character=is_char,
        colors=colors,
        is_monochrome=is_monochrome,
        spatial_layout=spatial_layout,
        aspect_hint=aspect_hint,
        recommended_size=rec_size,
        pace=pace,
        mood=mood,
    )


def build_visual_spec(prompt, brain=None, style_anchor=None, negative_prompt=None, max_chars=580):
    """Fix user prompt mistakes and construct a structured, non-clashing visual prompt & negative prompt."""
    info = analyze_prompt(prompt, brain=brain, mode="image")
    corrected = info["corrected"]
    entities = info.get("intent") or _extract_entities(corrected)
    conflicts = info.get("conflicts") or []

    parts = []
    if style_anchor:
        parts.append(style_anchor.strip().rstrip(",."))
    parts.append(corrected.rstrip("."))
    additions = []
    if not entities["style"] and not style_anchor:
        additions.append("rich natural detail, balanced composition")
    if not entities["lighting"]:
        additions.append("clear natural lighting")
    if not entities["camera"]:
        additions.append("sharp focus")
    if additions:
        parts.append(", ".join(additions))
    enhanced = ", ".join(p for p in parts if p)
    if len(enhanced) > max_chars:
        enhanced = enhanced[:max_chars].rsplit(" ", 1)[0].rstrip(", ")

    neg_parts = []
    if negative_prompt:
        neg_parts.append(str(negative_prompt).strip().rstrip(","))
    neg_parts.append("blurry, low contrast, muddy colors, distorted, watermark, text artifacts")
    if entities["style"] in ARTISTIC_STYLES:
        neg_parts.append("3D CGI, plastic sheen")
    elif entities["style"] in ("photorealistic photograph", "editorial photography"):
        neg_parts.append("cartoon, CGI, plastic skin")
    if entities["is_character"]:
        neg_parts.append("extra fingers, deformed hands, asymmetrical eyes, cropped head")
    merged_neg = ", ".join(p for p in neg_parts if p)
    if len(merged_neg) > max_chars:
        merged_neg = merged_neg[:max_chars].rsplit(",", 1)[0].strip()

    return dict(
        original=info["original"],
        corrected=corrected,
        enhanced=enhanced,
        negative_prompt=merged_neg,
        fixes=info["fixes"],
        conflicts=conflicts,
        recommended_size=entities.get("recommended_size", (768, 768)),
        entities=entities,
    )


def analyze_image(png_bytes, spec=None, media=None):
    """Score generated image quality via multi-scale perceptual, color/spatial, and optional VLM metrics."""
    from PIL import Image
    img = Image.open(BytesIO(png_bytes)).convert("RGB")
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    mean_luma = float(np.mean(luma))
    contrast = float(np.percentile(luma, 95) - np.percentile(luma, 5))
    h, w = luma.shape[:2]
    if h > 1 and w > 1:
        gx = float(np.mean(np.abs(np.diff(luma, axis=1))))
        gy = float(np.mean(np.abs(np.diff(luma, axis=0))))
        sharpness = 0.5 * (gx + gy)
    else:
        sharpness = 0.0
    saturation = float(np.mean(np.max(rgb, axis=-1) - np.min(rgb, axis=-1)))

    # Multi-scale structure ratio: natural/structured images retain strong 4x4 coarse gradients,
    # whereas high-frequency random static collapses under 4x4 averaging.
    structure_ratio = 1.0
    h4, w4 = h // 4, w // 4
    if h4 >= 4 and w4 >= 4 and sharpness > 1e-6:
        coarse = luma[:h4 * 4, :w4 * 4].reshape(h4, 4, w4, 4).mean(axis=(1, 3))
        cgx = float(np.mean(np.abs(np.diff(coarse, axis=1))))
        cgy = float(np.mean(np.abs(np.diff(coarse, axis=0))))
        coarse_grad = 0.5 * (cgx + cgy)
        structure_ratio = coarse_grad / max(sharpness, 1e-6)

    # Focal composition saliency: central 60% gradient energy vs full frame.
    focal_ratio = 1.0
    if h >= 10 and w >= 10 and sharpness > 1e-6:
        y0, y1 = int(h * 0.2), max(int(h * 0.2) + 2, int(h * 0.8))
        x0, x1 = int(w * 0.2), max(int(w * 0.2) + 2, int(w * 0.8))
        center = luma[y0:y1, x0:x1]
        cg = 0.5 * (float(np.mean(np.abs(np.diff(center, axis=1)))) + float(np.mean(np.abs(np.diff(center, axis=0)))))
        focal_ratio = cg / max(sharpness, 1e-6)

    hi_clip = float(np.mean(luma > 0.98))

    issues = []
    if not np.isfinite(mean_luma) or mean_luma < 0.05:
        issues.append("underexposed")
    elif mean_luma > 0.96:
        issues.append("overexposed")
    elif hi_clip > 0.75:
        issues.append("blown_highlights")
    if contrast < 0.06:
        issues.append("flat_low_contrast")
    if sharpness < 0.005:
        issues.append("blurry_or_blank")
    if sharpness > 0.16 and structure_ratio < 0.32:
        issues.append("high_frequency_noise")

    entities = (spec or {}).get("entities") or {}
    if entities:
        if entities.get("is_monochrome") and saturation > 0.16:
            issues.append("color_mismatch")
        elif (not entities.get("is_monochrome")
              and (len(entities.get("colors", ())) >= 2
                   or any(tok in (spec.get("corrected") or "").lower() for tok in ("vibrant", "colorful", "rainbow")))
              and saturation < 0.02):
            issues.append("desaturated_color_mismatch")
        layout = entities.get("spatial_layout") or {}
        lc = (layout.get("left") or {}).get("color")
        rc = (layout.get("right") or {}).get("color")
        if lc and rc and lc != rc and w >= 16 and {lc, rc} == {"red", "blue"}:
            left_rb = float(np.mean(rgb[:, :w // 2, 0] - rgb[:, :w // 2, 2]))
            right_rb = float(np.mean(rgb[:, w // 2:, 0] - rgb[:, w // 2:, 2]))
            red_rb, blue_rb = (left_rb, right_rb) if lc == "red" else (right_rb, left_rb)
            if red_rb < -0.08 and blue_rb > 0.08:
                issues.append("spatial_layout_mismatch")

    exp_score = max(0.0, 1.0 - abs(mean_luma - 0.5) * 1.9)
    contrast_score = min(1.0, contrast / 0.45)
    sharp_score = min(1.0, sharpness / 0.04)
    sat_score = min(1.0, 0.4 + saturation * 1.5)
    intrinsic = 0.30 * exp_score + 0.30 * contrast_score + 0.30 * sharp_score + 0.10 * sat_score
    if issues:
        intrinsic *= max(0.20, 1.0 - 0.25 * len(issues))

    semantic = None
    critique = ""
    if media is not None and getattr(media, "vision", None) and spec:
        target = spec.get("corrected") or spec.get("original") or ""
        if target:
            try:
                question = (f"Check if this image matches '{target[:220]}'. "
                            "Reply MATCH if accurate, or briefly list missing subjects or visual defects.")
                try:
                    critique = media.describe(png_bytes, question, limit=80)["text"]
                except TypeError:
                    critique = media.describe(png_bytes, question)["text"]
                low_c = critique.lower()
                defect_hits = sum(w in low_c for w in ("missing", "blank", "blurry", "distorted", "corrupted", "wrong", "empty", "dark"))
                if "match" in low_c and defect_hits == 0:
                    semantic = 0.95
                else:
                    keywords = [w for w in re.findall(r"[a-z]{4,}", target.lower()) if w not in STOPWORDS][:8]
                    overlap = sum(w in low_c for w in keywords) / max(1, len(keywords))
                    semantic = max(0.05, min(1.0, 0.55 + 0.35 * overlap - 0.30 * defect_hits))
                if semantic < 0.45:
                    issues.append("semantic_mismatch")
            except Exception:
                semantic = None

    score = round(0.45 * intrinsic + 0.55 * semantic, 3) if semantic is not None else round(intrinsic, 3)
    return dict(
        ok=(score >= 0.55 and not issues),
        score=score,
        intrinsic_score=round(intrinsic, 3),
        semantic_score=round(semantic, 3) if semantic is not None else None,
        issues=issues,
        critique=critique,
        metrics=dict(
            mean_luma=round(mean_luma, 3),
            contrast=round(contrast, 3),
            sharpness=round(sharpness, 4),
            structure_ratio=round(structure_ratio, 3),
            focal_ratio=round(focal_ratio, 3),
        ),
    )


# Up-to-12-second story-consistent video director -------------------------------
def _shot_durations(seconds, max_shot_seconds=4, pace="auto"):
    secs = max(1, min(int(seconds), MAX_VIDEO_SECONDS))
    cap = max(2, min(int(max_shot_seconds), 4))
    if pace == "fast" and secs >= 9:
        n = 4
    elif secs <= cap:
        return [secs]
    else:
        n = 2 if secs <= cap * 2 else (4 if cap <= 3 and secs >= 10 else 3)
    base, rem = divmod(secs, n)
    return [base + (1 if i >= n - rem else 0) for i in range(n)]


def _choose_camera(action, idx, count):
    low = action.lower()
    if re.search(r"\b(rise|rising|climb|tower|sky|summit|soar|upward|northern lights|aurora|stars)\b", low):
        return "tilt_up"
    if re.search(r"\b(descend|dive|fall|valley|below|downward|canyon)\b", low):
        return "tilt_down"
    if re.search(r"\b(cross|crossing|run|running|sprint|follow|chase|walk|walking|ride|travel)\b", low):
        return "pan_right" if idx % 2 == 0 else "pan_left"
    if re.search(r"\b(reveal|horizon|vast|landscape|overview|pull back)\b", low):
        return "zoom_out"
    if re.search(r"\b(rest|resting|calm|quiet|still|sleep|serene|peaceful)\b", low):
        return "static_breathe"
    if re.search(r"\b(approach|enter|entering|drift|glide)\b", low):
        return "dolly_diagonal"
    defaults = ("zoom_in", "pan_right", "dolly_diagonal", "zoom_out")
    if count == 3:
        defaults = ("zoom_in", "pan_right", "zoom_out")
    return defaults[idx % len(defaults)]


def _transition_for_camera(camera):
    if camera == "pan_right":
        return "smoothleft"
    if camera == "pan_left":
        return "smoothright"
    return "fade"


def _split_story_beats(corrected, count, entities):
    if count == 1:
        cam = _choose_camera(corrected, 0, 1)
        return [dict(beat="main", action=corrected, camera=cam, transition=_transition_for_camera(cam))]
    raw_clauses = [
        c.strip(" ,.;") for c in re.split(
            r"\b(?:and then|then|next|after that|finally|eventually|while|as)\b|[.;]",
            corrected, flags=re.I,
        ) if len(c.strip(" ,.;")) >= 4
    ]
    labels_by_count = {
        2: ("opening", "resolution"),
        3: ("opening", "development", "resolution"),
        4: ("opening", "rising_action", "climax", "resolution"),
    }
    labels = labels_by_count.get(count, tuple(f"shot_{i + 1}" for i in range(count)))
    if len(raw_clauses) >= count:
        if len(raw_clauses) > count:
            merged = raw_clauses[:count - 1] + [", ".join(raw_clauses[count - 1:])]
        else:
            merged = raw_clauses
        out = []
        for i in range(count):
            cam = _choose_camera(merged[i], i, count)
            out.append(dict(beat=labels[i], action=merged[i], camera=cam, transition=_transition_for_camera(cam)))
        return out

    subj = entities["subject"]
    if count == 2:
        beats = [
            ("opening", f"wide establishing view introducing {subj}", "zoom_in"),
            ("resolution", f"closer dynamic follow-up focusing on {subj} in motion", "pan_right"),
        ]
    elif count == 4:
        beats = [
            ("opening", f"wide establishing shot introducing {subj}", "zoom_in"),
            ("rising_action", f"tracking movement following {subj} entering the scene", "pan_right"),
            ("climax", f"dynamic diagonal push focusing on {subj} at peak intensity", "dolly_diagonal"),
            ("resolution", f"expressive finishing reveal of {subj}", "zoom_out"),
        ]
    else:
        beats = [
            ("opening", f"wide establishing shot introducing {subj}", "zoom_in"),
            ("development", f"medium tracking shot following {subj} as the scene unfolds", "pan_right"),
            ("resolution", f"expressive close-up finishing moment of {subj}", "zoom_out"),
        ]
    return [dict(beat=b, action=a, camera=c, transition=_transition_for_camera(c)) for b, a, c in beats]


def _brain_story_beats(brain, corrected, count):
    if brain is None or count <= 1:
        return None
    try:
        from team import first_json
        system = (
            f"Break the video idea into exactly {count} consecutive shots that keep the exact same character, "
            "outfit, setting, lighting, and visual style. Reply with JSON only: "
            '{"character_anchor":"...","environment_anchor":"...","style_anchor":"...",'
            '"shots":[{"beat":"opening","action":"...","camera":"zoom_in"}]}. '
            f"Allowed cameras: {', '.join(ALLOWED_CAMERAS)}."
        )
        content, _, _ = brain.complete(
            [dict(role="system", content=system), dict(role="user", content=corrected)],
            [], threading.Event(),
        )
        obj = first_json(content or "", "{")
        if not isinstance(obj, dict) or not isinstance(obj.get("shots"), list) or len(obj["shots"]) != count:
            return None
        shots = []
        for row in obj["shots"]:
            if not isinstance(row, dict) or not isinstance(row.get("action"), str) or not row["action"].strip():
                return None
            cam = row.get("camera") if row.get("camera") in ALLOWED_CAMERAS else "zoom_in"
            shots.append(dict(
                beat=str(row.get("beat") or "shot")[:40],
                action=row["action"].strip()[:240],
                camera=cam,
                transition=_transition_for_camera(cam),
            ))
        return dict(
            character_anchor=str(obj.get("character_anchor") or "")[:160],
            environment_anchor=str(obj.get("environment_anchor") or "")[:160],
            style_anchor=str(obj.get("style_anchor") or "")[:160],
            shots=shots,
        )
    except Exception:
        return None


def plan_story(prompt, seconds=8, brain=None, max_shot_seconds=4, seed=None, narration=None, pace="auto"):
    """Build a 1-12 second multi-shot StoryPlan with locked character, setting, and style anchors."""
    secs = max(1, min(int(seconds), MAX_VIDEO_SECONDS))
    spec = build_visual_spec(prompt, brain=brain)
    corrected = spec["corrected"]
    entities = spec["entities"]
    durations = _shot_durations(secs, max_shot_seconds=max_shot_seconds, pace=pace)
    base_seed = int(seed) if seed is not None else int(hashlib.sha256(corrected.encode("utf-8")).hexdigest()[:8], 16) % (2**31)

    narr_info = analyze_prompt(narration, brain=brain, mode="narration") if narration else None

    character_anchor = entities["subject"]
    environment_anchor = entities["setting"] or (entities["lighting"] or "consistent natural environment")
    style_anchor = entities["style"] or "cinematic film still, consistent color grading, sharp focus"

    llm_story = _brain_story_beats(brain, corrected, len(durations))
    if llm_story is not None:
        character_anchor = llm_story["character_anchor"] or character_anchor
        environment_anchor = llm_story["environment_anchor"] or environment_anchor
        style_anchor = llm_story["style_anchor"] or style_anchor
        raw_shots = llm_story["shots"]
    else:
        raw_shots = _split_story_beats(corrected, len(durations), entities)

    shots = []
    for idx, (dur, beat) in enumerate(zip(durations, raw_shots)):
        if len(durations) == 1:
            shot_prompt = spec["enhanced"]
        else:
            pieces = [
                f"{style_anchor}",
                f"same subject: {character_anchor}",
                f"setting: {environment_anchor}" if environment_anchor and environment_anchor.lower() not in character_anchor.lower() else "",
                f"shot {idx + 1} ({beat['beat']}): {beat['action']}",
            ]
            shot_prompt = ", ".join(p.strip(" ,.") for p in pieces if p and p.strip(" ,."))
            if len(shot_prompt) > 580:
                shot_prompt = shot_prompt[:580].rsplit(" ", 1)[0].rstrip(", ")
        cam = beat["camera"]
        caption = beat["action"][:120].strip()
        if caption and caption[0].islower():
            caption = caption[0].upper() + caption[1:]
        shots.append(dict(
            index=idx,
            seconds=dur,
            beat=beat["beat"],
            action=beat["action"],
            camera=cam,
            transition=beat.get("transition") or _transition_for_camera(cam),
            caption=caption,
            seed=base_seed + idx,
            prompt=shot_prompt,
        ))

    return dict(
        original=spec["original"],
        corrected=corrected,
        fixes=spec["fixes"],
        conflicts=spec.get("conflicts", []),
        narration=narr_info["corrected"] if narr_info else None,
        narration_fixes=narr_info["fixes"] if narr_info else [],
        seconds=secs,
        pace=pace,
        mood=entities.get("mood", "neutral"),
        base_seed=base_seed,
        character_anchor=character_anchor,
        environment_anchor=environment_anchor,
        style_anchor=style_anchor,
        negative_prompt=spec["negative_prompt"],
        shots=shots,
    )


def _rgb_to_opponent(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    c1 = 0.5 * r + 0.5 * g - b
    c2 = r - g
    return np.stack([luma, c1, c2], axis=-1)


def _opponent_to_rgb(opp):
    luma, c1, c2 = opp[:, :, 0], opp[:, :, 1], opp[:, :, 2]
    r = luma + 0.114 * c1 + 0.644 * c2
    g = r - c2
    b = r - 0.5 * c2 - c1
    return np.stack([r, g, b], axis=-1)


def match_color_palette(frame, ref_frame, strength=0.65):
    """Perceptual opponent-color (L, C1, C2) Reinhard transfer harmonizing lighting without hue casts."""
    is_pil = hasattr(frame, "convert") and not isinstance(frame, np.ndarray)
    arr = np.asarray(frame.convert("RGB") if is_pil else frame, dtype=np.float32)
    ref = np.asarray(ref_frame.convert("RGB") if (hasattr(ref_frame, "convert") and not isinstance(ref_frame, np.ndarray)) else ref_frame, dtype=np.float32)
    if arr.ndim != 3 or ref.ndim != 3 or arr.shape[2] < 3 or ref.shape[2] < 3:
        return frame
    src = arr[:, :, :3]
    tgt = ref[:, :, :3]
    src_opp = _rgb_to_opponent(src)
    tgt_opp = _rgb_to_opponent(tgt)
    src_mean = src_opp.mean(axis=(0, 1), keepdims=True)
    src_std = np.maximum(src_opp.std(axis=(0, 1), keepdims=True), 1.0)
    tgt_mean = tgt_opp.mean(axis=(0, 1), keepdims=True)
    tgt_std = np.maximum(tgt_opp.std(axis=(0, 1), keepdims=True), 1.0)
    gains = tgt_std / src_std
    gains[:, :, 0] = np.clip(gains[:, :, 0], 0.55, 1.85)
    gains[:, :, 1:] = np.clip(gains[:, :, 1:], 0.60, 1.60)
    matched_rgb = _opponent_to_rgb((src_opp - src_mean) * gains + tgt_mean)
    s = max(0.0, min(1.0, float(strength)))
    out = np.clip(src * (1.0 - s) + matched_rgb * s, 0.0, 255.0).astype(np.uint8)
    if is_pil:
        from PIL import Image
        return Image.fromarray(out, mode="RGB")
    return out


def stabilize_temporal_consistency(frames, strength=0.55):
    """Suppress frame-to-frame luminance flicker via zero-phase forward-backward EMA smoothing."""
    from senses import _frame_to_rgb24
    cleaned = [_frame_to_rgb24(f) for f in frames]
    n = len(cleaned)
    if n < 3:
        return cleaned
    means = np.array([
        float(np.mean(0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]))
        for f in cleaned
    ], dtype=np.float32)
    beta = 0.65
    fwd = means.copy()
    for i in range(1, n):
        fwd[i] = beta * fwd[i - 1] + (1.0 - beta) * means[i]
    bwd = means.copy()
    for i in range(n - 2, -1, -1):
        bwd[i] = beta * bwd[i + 1] + (1.0 - beta) * means[i]
    target = 0.5 * (fwd + bwd)
    s = max(0.0, min(1.0, float(strength)))
    out = []
    for i, f in enumerate(cleaned):
        ratio = float(np.clip(1.0 + s * (target[i] / max(float(means[i]), 1.0) - 1.0), 0.85, 1.18))
        out.append(np.clip(f.astype(np.float32) * ratio, 0.0, 255.0).astype(np.uint8))
    return out


def _estimate_shift_fft(img_a, img_b, max_shift=8):
    """Estimate sub-shot translation (dy, dx) via 2D FFT normalized cross-power spectrum."""
    h, w = img_a.shape[:2]
    if h < 16 or w < 16:
        return 0, 0
    la = (0.299 * img_a[:, :, 0] + 0.587 * img_a[:, :, 1] + 0.114 * img_a[:, :, 2]).astype(np.float32)
    lb = (0.299 * img_b[:, :, 0] + 0.587 * img_b[:, :, 1] + 0.114 * img_b[:, :, 2]).astype(np.float32)
    la -= la.mean()
    lb -= lb.mean()
    if float(la.std()) < 1.0 or float(lb.std()) < 1.0:
        return 0, 0
    fa = np.fft.rfft2(la)
    fb = np.fft.rfft2(lb)
    cross = fa * np.conj(fb)
    cps = cross / (np.abs(cross) + 1e-8)
    corr = np.fft.irfft2(cps, s=(h, w))
    idx = int(np.argmax(corr))
    peak = float(corr.flat[idx])
    if peak < 0.12:
        return 0, 0
    py, px = divmod(idx, w)
    dy = py if py <= h // 2 else py - h
    dx = px if px <= w // 2 else px - w
    cap = min(int(max_shift), h // 8, w // 8)
    if abs(dy) > cap or abs(dx) > cap:
        return 0, 0
    return int(dy), int(dx)


def _shift_edge(frame, dy, dx):
    if dy == 0 and dx == 0:
        return frame
    h, w = frame.shape[:2]
    pad_y, pad_x = abs(dy), abs(dx)
    padded = np.pad(frame, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
    y0 = pad_y - dy
    x0 = pad_x - dx
    return padded[y0:y0 + h, x0:x0 + w]


def blend_frames(shot_frame_lists, overlap=4, align_motion=True):
    """Cosine-eased, phase-correlation motion-aligned shot crossfade into RGB uint8 frames."""
    from senses import _frame_to_rgb24
    cleaned = [[_frame_to_rgb24(f) for f in shot] for shot in shot_frame_lists if shot]
    if not cleaned:
        return []
    out = list(cleaned[0])
    for nxt in cleaned[1:]:
        k = min(int(overlap), len(out) // 3, len(nxt) // 3)
        if k > 0 and out[-1].shape == nxt[0].shape:
            tail = out[-k:]
            out = out[:-k]
            dy, dx = _estimate_shift_fft(tail[-1], nxt[0]) if align_motion else (0, 0)
            for i in range(k):
                alpha = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / float(k + 1))
                f_a = _shift_edge(tail[i], int(round(-alpha * dy)), int(round(-alpha * dx)))
                f_b = _shift_edge(nxt[i], int(round((1.0 - alpha) * dy)), int(round((1.0 - alpha) * dx)))
                mixed = f_a.astype(np.float32) * (1.0 - alpha) + f_b.astype(np.float32) * alpha
                out.append(np.clip(mixed, 0.0, 255.0).astype(np.uint8))
            out.extend(nxt[k:])
        else:
            out.extend(nxt)
    return out


def evaluate_video_consistency(frames_or_shots):
    """Score cross-shot palette coherence, temporal luminance stability, and shot image quality."""
    from PIL import Image
    from senses import _frame_to_rgb24
    if not frames_or_shots:
        return dict(ok=False, score=0.0, palette_consistency=0.0, temporal_stability=0.0, shot_quality=0.0)
    # Normalize into list-of-shots where each shot is a list of RGB24 arrays.
    first = frames_or_shots[0]
    if isinstance(first, (list, tuple)):
        shots = [[_frame_to_rgb24(f) for f in shot] for shot in frames_or_shots if shot]
    else:
        shots = [[_frame_to_rgb24(f)] for f in frames_or_shots]
    if not shots:
        return dict(ok=False, score=0.0, palette_consistency=0.0, temporal_stability=0.0, shot_quality=0.0)

    shot_means = []
    qual_scores = []
    stab_scores = []
    for shot in shots:
        mid = shot[len(shot) // 2]
        opp = _rgb_to_opponent(mid.astype(np.float32))
        shot_means.append(opp.mean(axis=(0, 1)))
        buf = BytesIO()
        Image.fromarray(mid, mode="RGB").save(buf, format="PNG")
        qual_scores.append(analyze_image(buf.getvalue())["score"])
        if len(shot) >= 2:
            lumas = [float(np.mean(0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2])) for f in shot]
            diffs = np.abs(np.diff(lumas))
            stab_scores.append(max(0.0, 1.0 - float(np.mean(diffs)) / 35.0))
        else:
            stab_scores.append(1.0)

    if len(shot_means) >= 2:
        spread = float(np.mean(np.std(np.stack(shot_means, axis=0), axis=0)))
        palette_consistency = max(0.0, min(1.0, 1.0 - spread / 55.0))
    else:
        palette_consistency = 1.0
    temporal_stability = float(np.mean(stab_scores))
    shot_quality = float(np.mean(qual_scores))
    score = round(0.40 * palette_consistency + 0.30 * temporal_stability + 0.30 * shot_quality, 3)
    return dict(
        ok=(score >= 0.55),
        score=score,
        palette_consistency=round(palette_consistency, 3),
        temporal_stability=round(temporal_stability, 3),
        shot_quality=round(shot_quality, 3),
    )


# Studio procedural soundscape, sidechain ducking & WebVTT captions -------------
def synthesize_soundscape(prompt_or_story, seconds, sample_rate=24000, seed=0):
    """Synthesize a gentle, scene-matched procedural ambient audio bed (float32 mono, zero deps)."""
    text = prompt_or_story.get("corrected", "") if isinstance(prompt_or_story, dict) else str(prompt_or_story or "")
    low = text.lower()
    sr = int(sample_rate)
    n = max(sr // 4, int(round(float(seconds) * sr)))
    t = np.linspace(0.0, n / float(sr), n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    if re.search(r"\b(ocean|sea|wave|waves|stream|river|rain|waterfall|lake|beach|water)\b", low):
        white = rng.standard_normal(n).astype(np.float32)
        # Running-mean low-pass filter for organic surf/water texture
        kernel = np.ones(48, dtype=np.float32) / 48.0
        surf = np.convolve(white, kernel, mode="same")
        swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.18 * t + 0.4)
        shimmer = 0.08 * np.sin(2.0 * np.pi * 220.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.11 * t))
        sig = surf * swell * 1.4 + shimmer
    elif re.search(r"\b(space|galaxy|cyberpunk|neon|futuristic|robot|astronaut|sci-fi)\b", low):
        lfo = 0.7 + 0.3 * np.sin(2.0 * np.pi * 0.22 * t)
        sig = (
            0.40 * np.sin(2.0 * np.pi * 110.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 165.0 * t + 0.3)
            + 0.20 * np.sin(2.0 * np.pi * 220.5 * t)
            + 0.15 * np.sin(2.0 * np.pi * 330.0 * t) * lfo
        )
    elif re.search(r"\b(forest|mountain|snow|wind|meadow|valley|desert|trees|nature|fox|bird)\b", low):
        white = rng.standard_normal(n).astype(np.float32)
        kernel = np.ones(96, dtype=np.float32) / 96.0
        breeze = np.convolve(white, kernel, mode="same") * (0.6 + 0.4 * np.sin(2.0 * np.pi * 0.15 * t))
        pad = 0.22 * np.sin(2.0 * np.pi * 146.83 * t) + 0.15 * np.sin(2.0 * np.pi * 220.0 * t)
        sig = breeze * 1.2 + pad * (0.65 + 0.35 * np.sin(2.0 * np.pi * 0.09 * t))
    else:
        # Warm cinematic harmonic pad (A2 + E3 + A3 + C4)
        env = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.14 * t)
        sig = (
            0.38 * np.sin(2.0 * np.pi * 110.0 * t)
            + 0.28 * np.sin(2.0 * np.pi * 164.81 * t)
            + 0.20 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.14 * np.sin(2.0 * np.pi * 261.63 * t)
        ) * env

    sig = np.asarray(sig, dtype=np.float32)
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig * (0.18 / peak)
    fade_in = min(n // 4, int(0.4 * sr))
    fade_out = min(n // 4, int(0.5 * sr))
    if fade_in > 0:
        sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        sig[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return np.clip(sig, -0.35, 0.35).astype(np.float32)


def mix_audio_tracks(voice_samples, bg_samples, sample_rate=24000, duck_db=-11.0):
    """Mix voiceover and ambient soundscape with smooth sidechain ducking and soft-knee limiting."""
    sr = int(sample_rate)
    v = np.asarray(voice_samples, dtype=np.float32).reshape(-1)
    bg = np.asarray(bg_samples, dtype=np.float32).reshape(-1)
    target_n = max(v.size, bg.size)
    if target_n == 0:
        return np.zeros(0, dtype=np.float32)
    if v.size < target_n:
        v = np.pad(v, (0, target_n - v.size))
    if bg.size < target_n:
        bg = np.pad(bg, (0, target_n - bg.size))

    # Block RMS speech activity detector (25ms frames) with asymmetric 80ms attack / 300ms release.
    hop = max(1, int(0.025 * sr))
    n_blocks = (target_n + hop - 1) // hop
    padded = np.pad(v, (0, n_blocks * hop - target_n))
    rms = np.sqrt(np.mean(padded.reshape(n_blocks, hop) ** 2, axis=1) + 1e-12)
    active = (rms > 0.025).astype(np.float32)
    atk = math.exp(-0.025 / 0.08)
    rel = math.exp(-0.025 / 0.30)
    env = np.zeros(n_blocks, dtype=np.float32)
    cur = 0.0
    for i in range(n_blocks):
        a = float(active[i])
        coeff = atk if a > cur else rel
        cur = coeff * cur + (1.0 - coeff) * a
        env[i] = cur
    block_gain = 1.0 - env * (1.0 - (10.0 ** (float(duck_db) / 20.0)))
    gain = np.repeat(block_gain, hop)[:target_n]
    mixed = v + bg * gain
    return (np.tanh(mixed * 1.05) * 0.94).astype(np.float32)


def _fmt_vtt_ts(seconds):
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def build_webvtt(story, total_seconds=None):
    """Build synchronized WEBVTT captions aligned to shot beats or polished narration."""
    shots = list((story or {}).get("shots") or [])
    if not shots:
        dur = float(total_seconds or (story or {}).get("seconds") or 4)
        text = (story or {}).get("narration") or (story or {}).get("corrected") or ""
        return f"WEBVTT\n\n00:00:00.000 --> {_fmt_vtt_ts(dur)}\n{text.strip()}\n"

    total = float(total_seconds or sum(float(s.get("seconds", 4)) for s in shots) or 1.0)
    raw_sum = sum(float(s.get("seconds", 4)) for s in shots) or total
    scale = total / raw_sum

    narration = (story or {}).get("narration")
    cue_texts = None
    if narration:
        sents = [p.strip() for p in re.split(r"(?<=[.!?])\s+", narration.strip()) if p.strip()]
        if len(sents) == len(shots):
            cue_texts = sents
        else:
            words = narration.strip().split()
            if words:
                cue_texts = []
                start_w = 0
                for idx, shot in enumerate(shots):
                    if idx == len(shots) - 1:
                        chunk = words[start_w:]
                    else:
                        take = max(1, round(len(words) * float(shot.get("seconds", 4)) / raw_sum))
                        chunk = words[start_w:start_w + take]
                        start_w += take
                    cue_texts.append(" ".join(chunk) or shot.get("caption") or shot.get("action", ""))
    if not cue_texts:
        cue_texts = [s.get("caption") or s.get("action", "") for s in shots]

    lines = ["WEBVTT", ""]
    cursor = 0.0
    for idx, (shot, text) in enumerate(zip(shots, cue_texts)):
        dur = float(shot.get("seconds", 4)) * scale
        end = total if idx == len(shots) - 1 else min(total, cursor + dur)
        lines.append(f"{_fmt_vtt_ts(cursor)} --> {_fmt_vtt_ts(end)}")
        lines.append(text.strip())
        lines.append("")
        cursor = end
    return "\n".join(lines)


# Deep audio, video & image analysis + procedural music, SFX & SVG graphics ----
_PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def analyze_audio_signal(samples, sample_rate=24000):
    """Pure-NumPy audio DSP telemetry: loudness, clipping, segments, spectrum, BPM, musical key, and class."""
    sr = max(1000, int(sample_rate))
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return dict(
            duration_sec=0.0, sample_rate=sr, rms_dbfs=-120.0, peak_dbfs=-120.0,
            crest_factor_db=0.0, clipping_samples=0, silence_ratio=1.0, active_segments=[],
            spectral_centroid_hz=0.0, spectral_rolloff_hz=0.0,
            band_energy=dict(sub_bass=0.0, bass=0.0, mid=0.0, presence=0.0, brilliance=0.0),
            tempo_bpm=None, musical_key=None, classification="silence",
        )
    duration = n / float(sr)
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2) + 1e-18))
    peak = float(np.max(np.abs(arr)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 2)
    peak_db = round(20.0 * math.log10(max(peak, 1e-6)), 2)
    crest_db = round(max(0.0, peak_db - rms_db), 2)
    clipping = int(np.sum(np.abs(arr) >= 0.99))

    # 25ms frame RMS envelope for silence detection, active segments, and onset tempo estimation.
    hop = max(1, int(0.025 * sr))
    n_frames = max(1, (n + hop - 1) // hop)
    padded = np.pad(arr, (0, n_frames * hop - n))
    frame_rms = np.sqrt(np.mean(padded.reshape(n_frames, hop).astype(np.float64) ** 2, axis=1) + 1e-18)
    thresh = max(0.015, peak * 0.08)
    active = frame_rms > thresh
    silence_ratio = round(float(1.0 - np.mean(active)), 3)

    segments = []
    in_seg = False
    seg_start = 0.0
    for i, flag in enumerate(active):
        t = i * hop / float(sr)
        if flag and not in_seg:
            seg_start = t
            in_seg = True
        elif not flag and in_seg:
            if t - seg_start >= 0.05:
                segments.append([round(seg_start, 2), round(t, 2)])
            in_seg = False
    if in_seg:
        segments.append([round(seg_start, 2), round(duration, 2)])

    # Global spectrum (capped at 131072 samples for fast deterministic FFT).
    win_n = min(n, 131072)
    seg = arr[:win_n].astype(np.float64) * np.hanning(win_n)
    mag = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(win_n, d=1.0 / sr)
    power = mag ** 2
    tot_pow = float(np.sum(power)) + 1e-18
    tot_mag = float(np.sum(mag)) + 1e-18
    centroid = round(float(np.sum(freqs * mag) / tot_mag), 1)
    cumsum = np.cumsum(power)
    rolloff_idx = int(np.searchsorted(cumsum, 0.85 * tot_pow))
    rolloff = round(float(freqs[min(rolloff_idx, len(freqs) - 1)]), 1)

    def _band(lo, hi):
        mask = (freqs >= lo) & (freqs < hi)
        return round(float(np.sum(power[mask]) / tot_pow), 3) if np.any(mask) else 0.0

    band_energy = dict(
        sub_bass=_band(20, 80),
        bass=_band(80, 250),
        mid=_band(250, 2000),
        presence=_band(2000, 6000),
        brilliance=_band(6000, sr * 0.5),
    )

    # Tempo (BPM) from half-wave rectified onset envelope autocorrelation over [60, 185] BPM.
    tempo_bpm = None
    if duration >= 1.5 and n_frames >= 40 and peak > 0.02:
        onset = np.maximum(0.0, np.diff(frame_rms, prepend=frame_rms[0]))
        if float(np.std(onset)) > 1e-6:
            onset_z = onset - float(np.mean(onset))
            ac = np.correlate(onset_z, onset_z, mode="full")[len(onset_z) - 1:]
            fps_env = sr / float(hop)
            lo_lag = max(2, int(round(fps_env * 60.0 / 185.0)))
            hi_lag = min(len(ac) - 1, int(round(fps_env * 60.0 / 60.0)))
            if hi_lag > lo_lag and ac[0] > 1e-12:
                window = ac[lo_lag:hi_lag + 1]
                best_rel = int(np.argmax(window))
                if float(window[best_rel]) > 0.12 * float(ac[0]):
                    best_lag = lo_lag + best_rel
                    tempo_bpm = round(60.0 * fps_env / float(best_lag), 1)

    # Musical key via 12-pitch-class chroma folding + Krumhansl-Schmuckler correlation.
    musical_key = None
    if peak > 0.015 and tot_pow > 1e-10:
        chroma = np.zeros(12, dtype=np.float64)
        valid = (freqs >= 65.0) & (freqs <= 2100.0)
        if np.any(valid):
            vf = freqs[valid]
            vp = power[valid]
            midi = np.round(69.0 + 12.0 * np.log2(vf / 440.0)).astype(np.int64)
            pcs = midi % 12
            for pc in range(12):
                chroma[pc] = float(np.sum(vp[pcs == pc]))
            if float(np.sum(chroma)) > 1e-12:
                c_norm = chroma - chroma.mean()
                c_std = float(np.std(c_norm))
                if c_std > 1e-9:
                    best_r, best_name = -2.0, None
                    for shift in range(12):
                        for prof, mode_name in ((_KS_MAJOR, "major"), (_KS_MINOR, "minor")):
                            p = np.roll(prof, shift)
                            p_norm = p - p.mean()
                            r = float(np.dot(c_norm, p_norm) / (c_std * float(np.std(p_norm)) * 12.0))
                            if r > best_r:
                                best_r = r
                                best_name = f"{_PITCH_NAMES[shift]} {mode_name}"
                    if best_r > 0.2:
                        musical_key = best_name

    # Lightweight zero-crossing rate & spectral flatness heuristic classification.
    zcr = float(np.mean(arr[:-1] * arr[1:] < 0)) if n > 1 else 0.0
    if rms_db < -55.0 or silence_ratio > 0.96:
        kind = "silence"
    elif duration < 1.2 and crest_db > 11.0:
        kind = "percussive_or_sfx"
    elif tempo_bpm is not None or (musical_key is not None and band_energy["bass"] + band_energy["sub_bass"] > 0.12):
        kind = "music_or_tonal"
    elif 0.25 <= band_energy["mid"] <= 0.95 and zcr < 0.25 and silence_ratio >= 0.05:
        kind = "speech_like"
    else:
        kind = "ambient"

    return dict(
        duration_sec=round(duration, 3),
        sample_rate=sr,
        rms_dbfs=rms_db,
        peak_dbfs=peak_db,
        crest_factor_db=crest_db,
        clipping_samples=clipping,
        silence_ratio=silence_ratio,
        active_segments=segments[:32],
        spectral_centroid_hz=centroid,
        spectral_rolloff_hz=rolloff,
        band_energy=band_energy,
        tempo_bpm=tempo_bpm,
        musical_key=musical_key,
        classification=kind,
    )


def _rgb_to_hex(rgb):
    r, g, b = [max(0, min(255, int(round(float(c))))) for c in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _rel_luminance_rgb(rgb):
    def _lin(c):
        x = max(0.0, min(1.0, float(c) / 255.0))
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def inspect_image_details(png_or_rgb):
    """Deep offline image/UI/chart inspection: resolution, palette, WCAG contrast, layout zones, and quality."""
    from PIL import Image
    from senses import _frame_to_rgb24
    if isinstance(png_or_rgb, (bytes, bytearray)):
        img = Image.open(BytesIO(png_or_rgb)).convert("RGB")
        png_bytes = bytes(png_or_rgb)
    elif hasattr(png_or_rgb, "convert") and not isinstance(png_or_rgb, np.ndarray):
        img = png_or_rgb.convert("RGB")
        buf = BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()
    else:
        arr = _frame_to_rgb24(png_or_rgb)
        img = Image.fromarray(arr, mode="RGB")
        buf = BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

    w, h = img.size
    small = img.resize((min(128, max(16, w)), min(128, max(16, h))))
    arr = np.asarray(small, dtype=np.float32)

    # Quantized dominant 5-color palette via PIL adaptive median-cut quantizer.
    qimg = small.quantize(colors=5, method=Image.Quantize.MEDIANCUT)
    pal = qimg.getpalette() or []
    counts = sorted((qimg.getcolors() or []), reverse=True)
    total_px = max(1, small.width * small.height)
    palette = []
    for cnt, idx in counts[:5]:
        base = idx * 3
        if base + 2 < len(pal):
            rgb = (pal[base], pal[base + 1], pal[base + 2])
            palette.append(dict(hex=_rgb_to_hex(rgb), rgb=list(rgb), share=round(cnt / total_px, 3)))

    lums = sorted(_rel_luminance_rgb(p["rgb"]) for p in palette) if palette else [0.0, 1.0]
    wcag_contrast = round((lums[-1] + 0.05) / (lums[0] + 0.05), 2) if len(lums) >= 2 else 1.0

    # Edge density across layout zones (top bar, left sidebar, center hero) for UI/chart awareness.
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edges = np.hypot(gx, gy)
    sh, sw = edges.shape
    top_band = float(np.mean(edges[:max(1, sh // 6), :]))
    left_band = float(np.mean(edges[:, :max(1, sw // 5)]))
    center_zone = float(np.mean(edges[sh // 6:max(sh // 6 + 1, 5 * sh // 6), sw // 5:max(sw // 5 + 1, 4 * sw // 5)]))
    overall_edges = float(np.mean(edges))

    qa = analyze_image(png_bytes)
    return dict(
        width=w,
        height=h,
        aspect_ratio=round(w / max(1, h), 3),
        palette=palette,
        wcag_contrast_range=wcag_contrast,
        layout_zones=dict(
            header_edge_density=round(top_band, 2),
            sidebar_edge_density=round(left_band, 2),
            center_edge_density=round(center_zone, 2),
            overall_edge_density=round(overall_edges, 2),
        ),
        quality=qa,
    )


def compare_images_perceptual(img_a, img_b):
    """Compare two images: MAE, PSNR (dB), structural similarity, palette drift, and changed bounding box."""
    from PIL import Image
    from senses import _frame_to_rgb24

    def _to_arr(item):
        if isinstance(item, (bytes, bytearray)):
            return np.asarray(Image.open(BytesIO(item)).convert("RGB"), dtype=np.uint8)
        return _frame_to_rgb24(item)

    a = _to_arr(img_a)
    b = _to_arr(img_b)
    if a.shape[:2] != b.shape[:2]:
        b = np.asarray(Image.fromarray(b, mode="RGB").resize((a.shape[1], a.shape[0])), dtype=np.uint8)
    fa = a.astype(np.float32)
    fb = b.astype(np.float32)
    diff = np.abs(fa - fb)
    mae = float(np.mean(diff))
    mse = float(np.mean((fa - fb) ** 2))
    psnr = 99.0 if mse < 1e-6 else round(10.0 * math.log10((255.0 ** 2) / mse), 2)

    la = 0.299 * fa[:, :, 0] + 0.587 * fa[:, :, 1] + 0.114 * fa[:, :, 2]
    lb = 0.299 * fb[:, :, 0] + 0.587 * fb[:, :, 1] + 0.114 * fb[:, :, 2]
    mu_a, mu_b = float(la.mean()), float(lb.mean())
    va, vb = float(la.var()), float(lb.var())
    cov = float(np.mean((la - mu_a) * (lb - mu_b)))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    ssim = round(max(0.0, min(1.0, float(ssim))), 4)

    mask = np.mean(diff, axis=2) > 12.0
    changed_ratio = round(float(np.mean(mask)), 4)
    changed_box = None
    if np.any(mask):
        ys, xs = np.where(mask)
        h, w = a.shape[:2]
        changed_box = [
            round(int(xs.min()) / float(w), 3),
            round(int(ys.min()) / float(h), 3),
            round((int(xs.max()) + 1) / float(w), 3),
            round((int(ys.max()) + 1) / float(h), 3),
        ]
    return dict(
        mae=round(mae, 3),
        psnr_db=psnr,
        ssim=ssim,
        changed_ratio=changed_ratio,
        changed_box=changed_box,
        identical=(mae < 0.01),
    )


def analyze_video_frames(timed_frames, duration=None, audio_samples=None, audio_sr=16000):
    """Offline scene-cut, FFT camera-motion, sharpness, palette, and audio-synced video analysis."""
    from PIL import Image
    from senses import _frame_to_rgb24
    if not timed_frames:
        return dict(duration_sec=float(duration or 0.0), frame_count=0, scenes=[], frames=[], audio=None)

    parsed = []
    for ts, item in timed_frames:
        if isinstance(item, (bytes, bytearray)):
            arr = np.asarray(Image.open(BytesIO(item)).convert("RGB"), dtype=np.uint8)
        else:
            arr = _frame_to_rgb24(item)
        parsed.append((float(ts), arr))
    parsed.sort(key=lambda x: x[0])

    frame_rows = []
    cut_indices = [0]
    prev_small = None
    prev_hist = None

    for idx, (ts, arr) in enumerate(parsed):
        small = np.asarray(Image.fromarray(arr, mode="RGB").resize((96, 64)), dtype=np.float32)
        luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
        brightness = round(float(luma.mean()) / 255.0, 3)
        contrast = round(float(luma.std()) / 128.0, 3)
        gx = np.diff(luma, axis=1)
        gy = np.diff(luma, axis=0)
        sharpness = round(float(np.mean(np.abs(gx)) + np.mean(np.abs(gy))) / 40.0, 3)
        dom_hex = _rgb_to_hex(small.mean(axis=(0, 1)))
        hist = np.concatenate([np.histogram(small[:, :, c], bins=16, range=(0, 256))[0] for c in range(3)]).astype(np.float32)
        hist /= max(1.0, float(hist.sum()))

        motion = "static"
        shift = [0, 0]
        cut_score = 0.0
        if prev_small is not None:
            hist_diff = float(np.sum(np.abs(hist - prev_hist))) * 0.5
            pix_diff = float(np.mean(np.abs(small - prev_small))) / 255.0
            cut_score = round(0.6 * hist_diff + 0.4 * pix_diff, 3)
            dy, dx = _estimate_shift_fft(prev_small.astype(np.uint8), small.astype(np.uint8), max_shift=12)
            shift = [int(dx), int(dy)]
            if cut_score >= 0.34:
                cut_indices.append(idx)
                motion = "scene_cut"
            elif abs(dx) >= 2 or abs(dy) >= 2:
                if abs(dx) >= abs(dy):
                    motion = "pan_right" if dx > 0 else "pan_left"
                else:
                    motion = "tilt_down" if dy > 0 else "tilt_up"
            elif pix_diff > 0.08:
                motion = "subject_motion"
        frame_rows.append(dict(
            index=idx,
            timestamp=round(ts, 2),
            brightness=brightness,
            contrast=contrast,
            sharpness=sharpness,
            dominant_color=dom_hex,
            cut_score=cut_score,
            shift_xy=shift,
            motion=motion,
        ))
        prev_small = small
        prev_hist = hist

    total_dur = float(duration) if duration is not None else (parsed[-1][0] if parsed else 0.0)
    scenes = []
    boundaries = cut_indices + [len(parsed)]
    for s_idx in range(len(boundaries) - 1):
        lo_i, hi_i = boundaries[s_idx], boundaries[s_idx + 1]
        chunk = frame_rows[lo_i:hi_i]
        if not chunk:
            continue
        best_frame = max(chunk, key=lambda r: r["sharpness"])
        motions = [r["motion"] for r in chunk if r["motion"] not in ("static", "scene_cut")]
        dominant_motion = motions[0] if motions else "static"
        scenes.append(dict(
            scene=s_idx + 1,
            start_sec=chunk[0]["timestamp"],
            end_sec=chunk[-1]["timestamp"],
            frame_count=len(chunk),
            sharpest_timestamp=best_frame["timestamp"],
            dominant_color=best_frame["dominant_color"],
            avg_brightness=round(sum(r["brightness"] for r in chunk) / len(chunk), 3),
            motion=dominant_motion,
        ))

    audio_info = None
    if audio_samples is not None and len(audio_samples):
        audio_info = analyze_audio_signal(audio_samples, sample_rate=audio_sr)

    return dict(
        duration_sec=round(total_dur, 2),
        frame_count=len(frame_rows),
        scene_count=len(scenes),
        scenes=scenes,
        frames=frame_rows,
        audio=audio_info,
    )


def build_contact_sheet(timed_frames, cols=4, thumb_width=320, thumb_height=180):
    """Build a PNG storyboard grid with timestamp badges for multi-frame visual inspection."""
    from PIL import Image, ImageDraw
    from senses import _frame_to_rgb24
    if not timed_frames:
        raise ValueError("Provide at least one frame for a contact sheet.")
    n = len(timed_frames)
    c = max(1, min(int(cols), n))
    rows = (n + c - 1) // c
    tw, th = max(64, int(thumb_width)), max(48, int(thumb_height))
    pad = 8
    sheet = Image.new("RGB", (c * tw + (c + 1) * pad, rows * th + (rows + 1) * pad), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)

    for idx, (ts, item) in enumerate(timed_frames):
        if isinstance(item, (bytes, bytearray)):
            im = Image.open(BytesIO(item)).convert("RGB")
        else:
            im = Image.fromarray(_frame_to_rgb24(item), mode="RGB")
        im = im.resize((tw, th))
        r_i, c_i = divmod(idx, c)
        x0 = pad + c_i * (tw + pad)
        y0 = pad + r_i * (th + pad)
        sheet.paste(im, (x0, y0))
        mins, rem = divmod(max(0.0, float(ts)), 60.0)
        badge = f"{int(mins):02d}:{rem:04.1f}"
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + len(badge) * 7 + 10, y0 + 24], fill=(10, 12, 18))
        draw.text((x0 + 11, y0 + 9), badge, fill=(240, 248, 255))

    buf = BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


_KEY_ROOTS = {
    "c": 261.63, "c#": 277.18, "db": 277.18, "d": 293.66, "d#": 311.13, "eb": 311.13,
    "e": 329.63, "f": 349.23, "f#": 369.99, "gb": 369.99, "g": 392.00, "g#": 415.30,
    "ab": 415.30, "a": 440.00, "a#": 466.16, "bb": 466.16, "b": 493.88,
}


def synthesize_music(prompt_or_style="cinematic", seconds=6.0, bpm=None, key="C", sample_rate=24000, seed=0):
    """Multi-track procedural music synthesizer (chords, bass, arpeggio, kick/snare/hat) in pure NumPy."""
    text = str(prompt_or_style or "cinematic").lower()
    if any(k in text for k in ("chiptune", "8bit", "8-bit", "retro", "arcade", "pixel", "game")):
        style = "chiptune"
    elif any(k in text for k in ("synthwave", "cyberpunk", "neon", "electronic", "techno")):
        style = "synthwave"
    elif any(k in text for k in ("lofi", "lo-fi", "chill", "study", "coffee")):
        style = "lofi"
    elif any(k in text for k in ("upbeat", "happy", "pop", "energetic", "funk", "dance")):
        style = "upbeat"
    elif any(k in text for k in ("ambient", "calm", "meditative", "space", "dream")):
        style = "ambient"
    else:
        style = "cinematic"

    presets = {
        "cinematic": (92, [0, 3, 5, 7, 10], [[0, 3, 7], [8, 12, 15], [3, 7, 10], [10, 14, 17]], False),
        "lofi": (78, [0, 3, 5, 7, 10], [[0, 3, 7, 10], [5, 8, 12, 15], [10, 14, 17, 20], [7, 10, 14, 17]], True),
        "synthwave": (114, [0, 2, 3, 7, 8], [[0, 3, 7], [8, 12, 15], [5, 8, 12], [7, 10, 14]], True),
        "chiptune": (132, [0, 2, 4, 7, 9], [[0, 4, 7], [7, 11, 14], [9, 12, 16], [5, 9, 12]], True),
        "upbeat": (122, [0, 2, 4, 7, 9], [[0, 4, 7], [5, 9, 12], [9, 12, 16], [7, 11, 14]], True),
        "ambient": (68, [0, 2, 4, 7, 9], [[0, 4, 7, 11], [5, 9, 12, 16], [9, 12, 16, 19], [7, 11, 14, 19]], False),
    }
    def_bpm, scale, prog, has_drums = presets[style]
    tempo = float(bpm if bpm is not None else def_bpm)
    tempo = max(55.0, min(190.0, tempo))
    root_hz = _KEY_ROOTS.get(str(key or "C").strip().lower().split()[0], 261.63)
    sr = max(8000, int(sample_rate))
    dur = max(0.5, min(60.0, float(seconds)))
    n = int(round(dur * sr))
    t = np.linspace(0.0, n / float(sr), n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    beat_sec = 60.0 / tempo
    bar_sec = beat_sec * 4.0
    out = np.zeros(n, dtype=np.float32)

    # 1. Polyphonic chord progression + bassline
    n_bars = max(1, int(math.ceil(dur / bar_sec)))
    for bar in range(n_bars):
        i0 = int(round(bar * bar_sec * sr))
        i1 = min(n, int(round((bar + 1) * bar_sec * sr)))
        if i1 <= i0:
            continue
        seg_t = t[i0:i1] - (bar * bar_sec)
        chord = prog[bar % len(prog)]
        env = np.minimum(1.0, seg_t / 0.08) * np.minimum(1.0, np.maximum(0.0, (bar_sec - seg_t) / 0.12))
        pad = np.zeros(i1 - i0, dtype=np.float32)
        for semi in chord:
            f = root_hz * (2.0 ** (semi / 12.0)) * 0.5
            if style == "chiptune":
                pad += np.sign(np.sin(2.0 * np.pi * f * seg_t)) * 0.14
            else:
                pad += (0.65 * np.sin(2.0 * np.pi * f * seg_t)
                        + 0.35 * np.sin(2.0 * np.pi * f * 2.003 * seg_t)) * 0.18
        bass_f = root_hz * (2.0 ** (chord[0] / 12.0)) * 0.25
        bass = np.sin(2.0 * np.pi * bass_f * seg_t) * (0.28 if style != "ambient" else 0.18)
        out[i0:i1] += (pad + bass) * env.astype(np.float32)

    # 2. Melodic arpeggio motif on 8th notes
    step_sec = beat_sec * (0.5 if style in ("chiptune", "synthwave", "upbeat") else 1.0)
    n_steps = int(math.ceil(dur / step_sec))
    for step in range(n_steps):
        if style == "ambient" and step % 2 == 1:
            continue
        i0 = int(round(step * step_sec * sr))
        i1 = min(n, int(round((step + 1) * step_sec * sr)))
        if i1 <= i0:
            continue
        st = t[i0:i1] - (step * step_sec)
        bar = int((step * step_sec) // bar_sec)
        chord = prog[bar % len(prog)]
        semi = chord[step % len(chord)] if step % 3 != 2 else scale[(step + bar) % len(scale)]
        f = root_hz * (2.0 ** (semi / 12.0))
        decay = np.exp(-st * (8.0 if style == "chiptune" else 4.5)).astype(np.float32)
        atk = np.minimum(1.0, st / 0.01).astype(np.float32)
        if style == "chiptune":
            wave_s = (2.0 / np.pi) * np.arcsin(np.sin(2.0 * np.pi * f * st))
        else:
            wave_s = 0.75 * np.sin(2.0 * np.pi * f * st) + 0.25 * np.sin(2.0 * np.pi * f * 2.0 * st)
        out[i0:i1] += (wave_s * atk * decay * 0.22).astype(np.float32)

    # 3. Synthesized drums (kick on 1/3, snare on 2/4, 8th hi-hat)
    if has_drums:
        n_beats = int(math.ceil(dur / beat_sec))
        for b in range(n_beats):
            i0 = int(round(b * beat_sec * sr))
            # Kick on beats 0, 2
            if b % 2 == 0 and i0 < n:
                k_len = min(n - i0, int(0.14 * sr))
                kt = np.arange(k_len, dtype=np.float32) / float(sr)
                freq = 140.0 * np.exp(-kt * 26.0) + 42.0
                phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
                out[i0:i0 + k_len] += (np.sin(phase) * np.exp(-kt * 16.0) * 0.36).astype(np.float32)
            # Snare on beats 1, 3
            if b % 2 == 1 and i0 < n:
                s_len = min(n - i0, int(0.11 * sr))
                st = np.arange(s_len, dtype=np.float32) / float(sr)
                noise = rng.standard_normal(s_len).astype(np.float32)
                body = np.sin(2.0 * np.pi * 185.0 * st)
                out[i0:i0 + s_len] += ((0.65 * noise + 0.35 * body) * np.exp(-st * 24.0) * 0.20).astype(np.float32)
            # Hi-hat on beat & off-beat
            for sub in (0.0, 0.5):
                hi0 = int(round((b + sub) * beat_sec * sr))
                if hi0 < n:
                    h_len = min(n - hi0, int(0.035 * sr))
                    ht = np.arange(h_len, dtype=np.float32) / float(sr)
                    wn = rng.standard_normal(h_len).astype(np.float32)
                    hp = np.diff(wn, prepend=0.0)
                    out[hi0:hi0 + h_len] += (hp * np.exp(-ht * 80.0) * 0.08).astype(np.float32)

    fade_in = min(n // 8, int(0.12 * sr))
    fade_out = min(n // 6, int(0.35 * sr))
    if fade_in > 0:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return (np.tanh(out * 1.1) * 0.90).astype(np.float32)


def synthesize_sfx(effect="coin", duration=None, sample_rate=24000, seed=0):
    """Synthesize crisp procedural game/UI/cinematic sound effects in pure NumPy."""
    fx = str(effect or "coin").lower().strip()
    sr = max(8000, int(sample_rate))
    defaults = {
        "coin": 0.28, "jump": 0.26, "laser": 0.30, "explosion": 0.75, "powerup": 0.55,
        "hit": 0.20, "click": 0.07, "success": 0.50, "error": 0.32, "whoosh": 0.45,
        "notification": 0.35, "thunder": 1.20,
    }
    dur = max(0.05, min(5.0, float(duration if duration is not None else defaults.get(fx, 0.35))))
    n = int(round(dur * sr))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    if fx == "coin":
        split = int(n * 0.28)
        sig = np.zeros(n, dtype=np.float32)
        sig[:split] = np.sin(2 * np.pi * 987.77 * t[:split])
        sig[split:] = np.sin(2 * np.pi * 1318.51 * t[split:])
        sig *= np.exp(-t * 9.0)
    elif fx == "jump":
        freq = 220.0 + 620.0 * (t / dur)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * np.exp(-t * 6.5)
    elif fx == "laser":
        freq = 1400.0 * np.exp(-t * 9.5) + 120.0
        phase = 2 * np.pi * np.cumsum(freq) / sr
        sig = (0.7 * np.sin(phase) + 0.3 * np.sign(np.sin(phase))) * np.exp(-t * 7.0)
    elif fx in ("explosion", "thunder"):
        noise = rng.standard_normal(n).astype(np.float32)
        k = np.ones(18 if fx == "explosion" else 42, dtype=np.float32)
        k /= k.sum()
        low = np.convolve(noise, k, mode="same")
        rumble = np.sin(2 * np.pi * (55.0 if fx == "explosion" else 38.0) * t)
        sig = (low * 2.2 + 0.4 * rumble) * np.exp(-t * (4.2 if fx == "explosion" else 2.0))
    elif fx in ("powerup", "success"):
        notes = [523.25, 659.25, 783.99, 1046.50]
        seg = max(1, n // len(notes))
        sig = np.zeros(n, dtype=np.float32)
        for i, f in enumerate(notes):
            lo, hi = i * seg, min(n, (i + 1) * seg)
            st = t[lo:hi] - t[lo]
            sig[lo:hi] = (0.75 * np.sin(2 * np.pi * f * st) + 0.25 * np.sin(4 * np.pi * f * st)) * np.exp(-st * 5.0)
    elif fx == "error":
        freq = np.where(t < dur * 0.5, 220.0, 165.0)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        sig = np.tanh(2.0 * np.sin(phase)) * np.exp(-t * 5.5)
    elif fx == "hit":
        noise = rng.standard_normal(n).astype(np.float32)
        sig = (0.55 * noise + 0.45 * np.sin(2 * np.pi * 110.0 * t)) * np.exp(-t * 20.0)
    elif fx == "click":
        sig = np.sin(2 * np.pi * 1600.0 * t) * np.exp(-t * 70.0)
    elif fx == "whoosh":
        noise = rng.standard_normal(n).astype(np.float32)
        k = np.ones(16, dtype=np.float32) / 16.0
        env = np.sin(np.pi * t / dur) ** 1.5
        sig = np.convolve(noise, k, mode="same") * env * 2.0
    else:  # notification
        sig = (0.65 * np.sin(2 * np.pi * 880.0 * t) + 0.35 * np.sin(2 * np.pi * 1320.0 * t)) * np.exp(-t * 8.0)

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig * (0.88 / peak)
    return np.clip(sig, -1.0, 1.0).astype(np.float32)


def parse_dialogue_script(script, voices=("af_heart", "am_adam", "bf_emma", "bm_george")):
    """Parse multi-speaker dialogue lines ('Speaker: text') into (speaker, voice, text) tuples."""
    if not isinstance(script, str) or not script.strip():
        raise ValueError("Provide a non-empty dialogue script.")
    assigned = {}
    turns = []
    voice_list = list(voices) or ["af_heart"]
    for raw in script.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9 _.-]{1,32}):\s+(.+)$", line)
        if m:
            speaker = m.group(1).strip()
            text = m.group(2).strip()
        else:
            speaker = "Narrator"
            text = line
        if speaker not in assigned:
            assigned[speaker] = voice_list[len(assigned) % len(voice_list)]
        turns.append((speaker, assigned[speaker], text))
    if not turns:
        raise ValueError("No speakable dialogue turns found.")
    return turns


def _svg_esc(value):
    return (
        str(value or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _sanitize_svg(svg_text):
    cleaned = re.sub(r"(?is)<script\b[^>]*>.*?</script>", "", str(svg_text))
    cleaned = re.sub(r"(?i)\bon[a-z]+\s*=\s*(\"[^\"]*\"|'[^']*')", "", cleaned)
    cleaned = re.sub(r"(?i)javascript:", "", cleaned)
    return cleaned


def _parse_chart_data(data, prompt):
    items = []
    if isinstance(data, dict):
        for k, v in data.items():
            try:
                items.append((str(k), float(v)))
            except (TypeError, ValueError):
                continue
    elif isinstance(data, list):
        for idx, row in enumerate(data):
            if isinstance(row, dict):
                lbl = str(row.get("label") or row.get("name") or f"Item {idx + 1}")
                val = row.get("value", row.get("y", 0))
                try:
                    items.append((lbl, float(val)))
                except (TypeError, ValueError):
                    continue
            elif isinstance(row, (list, tuple)) and len(row) >= 2:
                try:
                    items.append((str(row[0]), float(row[1])))
                except (TypeError, ValueError):
                    continue
    elif isinstance(data, str) and data.strip():
        for part in re.split(r"[,;\n]+", data.strip()):
            if ":" in part or "=" in part:
                k, v = re.split(r"[:=]", part, maxsplit=1)
                try:
                    items.append((k.strip(), float(v.strip().rstrip("%"))))
                except ValueError:
                    continue
    if not items:
        for k, v in re.findall(r"([A-Za-z0-9_ -]{1,20})\s*[:=]\s*(-?\d+(?:\.\d+)?)", str(prompt or "")):
            items.append((k.strip(), float(v)))
    if not items:
        items = [("Q1", 42.0), ("Q2", 68.0), ("Q3", 84.0), ("Q4", 96.0)]
    return items[:12]


def generate_svg_graphic(prompt, kind="auto", data=None, title=None, width=800, height=480):
    """Generate clean, accessible, XSS-safe SVG charts, flowcharts, icons, logos, sprites, or illustrations."""
    w = max(120, min(int(width), 2048))
    h = max(120, min(int(height), 2048))
    info = analyze_prompt(str(prompt or "Graphic"))
    clean = info["corrected"]
    low = clean.lower()
    k = str(kind or "auto").lower().strip()
    if k == "auto":
        if "pie" in low:
            k = "pie"
        elif "donut" in low:
            k = "donut"
        elif "line" in low and any(w_ in low for w_ in ("chart", "graph", "trend", "metric", "plot")):
            k = "line"
        elif data is not None or any(w_ in low for w_ in ("bar chart", "chart", "graph", "plot", "metrics")):
            k = "bar"
        elif "->" in str(prompt or "") or any(w_ in low for w_ in ("flowchart", "diagram", "architecture", "pipeline")):
            k = "flowchart"
        elif any(w_ in low for w_ in ("sprite", "spaceship", "hero", "monster", "pixel", "game icon")):
            k = "sprite"
        elif any(w_ in low for w_ in ("logo", "icon", "badge", "emblem")):
            k = "logo"
        else:
            k = "illustration"

    heading = _svg_esc((title or clean)[:72])
    palette = ["#38bdf8", "#34d399", "#a78bfa", "#f59e0b", "#f472b6", "#fb7185", "#22d3ee"]
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f'  <title>{heading}</title>',
        f'  <desc>{_svg_esc(clean[:200])}</desc>',
        '  <defs>',
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0f172a"/>',
        '      <stop offset="100%" stop-color="#1e293b"/>',
        '    </linearGradient>',
        '    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>',
        '    </marker>',
        '  </defs>',
        f'  <rect x="0" y="0" width="{w}" height="{h}" rx="18" fill="url(#bgGrad)"/>',
        f'  <text x="36" y="46" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="22" font-weight="700">{heading}</text>',
    ]

    if k in ("bar", "line"):
        items = _parse_chart_data(data, clean)
        max_v = max(max(abs(v) for _, v in items), 1.0)
        pad_l, pad_r, pad_t, pad_b = 64, 36, 78, 66
        cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
        for g_i in range(5):
            gy = pad_t + ch * g_i / 4.0
            gv = max_v * (1.0 - g_i / 4.0)
            body.append(f'  <line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#334155" stroke-dasharray="4 4"/>')
            body.append(f'  <text x="{pad_l - 10}" y="{gy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">{gv:.0f}</text>')
        if k == "bar":
            slot = cw / max(1, len(items))
            bw = max(14.0, slot * 0.62)
            for idx, (lbl, val) in enumerate(items):
                bh = max(2.0, (max(0.0, val) / max_v) * ch)
                bx = pad_l + idx * slot + (slot - bw) * 0.5
                by = pad_t + ch - bh
                col = palette[idx % len(palette)]
                body.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="6" fill="{col}"/>')
                body.append(f'  <text x="{bx + bw * 0.5:.1f}" y="{by - 8:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="12">{val:g}</text>')
                body.append(f'  <text x="{bx + bw * 0.5:.1f}" y="{pad_t + ch + 24:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="12">{_svg_esc(lbl[:12])}</text>')
        else:
            pts = []
            for idx, (lbl, val) in enumerate(items):
                px = pad_l + (cw * idx / max(1, len(items) - 1)) if len(items) > 1 else pad_l + cw * 0.5
                py = pad_t + ch - (max(0.0, val) / max_v) * ch
                pts.append((px, py, lbl, val))
            poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
            body.append(f'  <polyline fill="none" stroke="#38bdf8" stroke-width="3.5" points="{poly}"/>')
            for px, py, lbl, val in pts:
                body.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="#34d399" stroke="#0f172a" stroke-width="2"/>')
                body.append(f'  <text x="{px:.1f}" y="{py - 12:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="12">{val:g}</text>')
                body.append(f'  <text x="{px:.1f}" y="{pad_t + ch + 24:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="12">{_svg_esc(lbl[:12])}</text>')
    elif k in ("pie", "donut"):
        items = _parse_chart_data(data, clean)
        total = sum(max(0.0, v) for _, v in items) or 1.0
        cx, cy = int(w * 0.36), int(h * 0.54)
        rad = min(w * 0.26, h * 0.34)
        angle = -math.pi / 2.0
        for idx, (lbl, val) in enumerate(items):
            frac = max(0.0, val) / total
            nxt = angle + frac * 2.0 * math.pi
            x1, y1 = cx + rad * math.cos(angle), cy + rad * math.sin(angle)
            x2, y2 = cx + rad * math.cos(nxt), cy + rad * math.sin(nxt)
            large = 1 if frac > 0.5 else 0
            col = palette[idx % len(palette)]
            if frac >= 0.999:
                body.append(f'  <circle cx="{cx}" cy="{cy}" r="{rad:.1f}" fill="{col}"/>')
            else:
                body.append(f'  <path d="M {cx} {cy} L {x1:.1f} {y1:.1f} A {rad:.1f} {rad:.1f} 0 {large} 1 {x2:.1f} {y2:.1f} Z" fill="{col}"/>')
            ly = 96 + idx * 30
            lx = int(w * 0.66)
            body.append(f'  <rect x="{lx}" y="{ly - 12}" width="14" height="14" rx="3" fill="{col}"/>')
            body.append(f'  <text x="{lx + 22}" y="{ly}" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="14">{_svg_esc(lbl[:18])}: {val:g} ({frac * 100:.0f}%)</text>')
            angle = nxt
        if k == "donut":
            body.append(f'  <circle cx="{cx}" cy="{cy}" r="{rad * 0.54:.1f}" fill="#131c31"/>')
    elif k == "flowchart":
        raw_nodes = [p.strip() for p in re.split(r"->|=>|→", str(prompt or "")) if p.strip()]
        if len(raw_nodes) < 2:
            raw_nodes = ["Input", "Analyze", "Generate", "Verify", "Deliver"]
        raw_nodes = raw_nodes[:6]
        n = len(raw_nodes)
        gap = 28
        margin = 36
        bw = (w - 2 * margin - gap * (n - 1)) / max(1, n)
        bh = 86
        by = (h - bh) / 2.0 + 14
        for idx, label in enumerate(raw_nodes):
            bx = margin + idx * (bw + gap)
            col = palette[idx % len(palette)]
            body.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="12" fill="#1e293b" stroke="{col}" stroke-width="2.5"/>')
            body.append(f'  <text x="{bx + bw * 0.5:.1f}" y="{by + bh * 0.54:.1f}" text-anchor="middle" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="14" font-weight="600">{_svg_esc(label[:20])}</text>')
            if idx < n - 1:
                x1, x2 = bx + bw + 3, bx + bw + gap - 3
                ym = by + bh * 0.5
                body.append(f'  <line x1="{x1:.1f}" y1="{ym:.1f}" x2="{x2:.1f}" y2="{ym:.1f}" stroke="#38bdf8" stroke-width="2.5" marker-end="url(#arrow)"/>')
    elif k == "sprite":
        cx, cy = w / 2.0, h / 2.0 + 12
        body.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{min(w, h) * 0.30:.1f}" fill="#38bdf8" fill-opacity="0.12"/>')
        body.append(f'  <polygon points="{cx:.1f},{cy - 84:.1f} {cx + 68:.1f},{cy + 58:.1f} {cx:.1f},{cy + 28:.1f} {cx - 68:.1f},{cy + 58:.1f}" fill="#38bdf8" stroke="#f8fafc" stroke-width="3"/>')
        body.append(f'  <circle cx="{cx:.1f}" cy="{cy - 10:.1f}" r="18" fill="#0f172a" stroke="#34d399" stroke-width="3"/>')
        body.append(f'  <polygon points="{cx - 18:.1f},{cy + 46:.1f} {cx:.1f},{cy + 88:.1f} {cx + 18:.1f},{cy + 46:.1f}" fill="#f59e0b"/>')
    elif k == "logo":
        cx, cy = w / 2.0, h / 2.0 + 10
        r = min(w, h) * 0.27
        body.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="#38bdf8" stroke-width="8"/>')
        body.append(f'  <polygon points="{cx:.1f},{cy - r * 0.72:.1f} {cx + r * 0.65:.1f},{cy + r * 0.52:.1f} {cx - r * 0.65:.1f},{cy + r * 0.52:.1f}" fill="#34d399" fill-opacity="0.85"/>')
        initials = "".join(word[0].upper() for word in re.findall(r"[A-Za-z]+", clean)[:2]) or "VD"
        body.append(f'  <text x="{cx:.1f}" y="{cy + 14:.1f}" text-anchor="middle" fill="#0f172a" font-family="system-ui,sans-serif" font-size="38" font-weight="800">{_svg_esc(initials)}</text>')
    else:
        # Layered geometric illustration (sky glow, horizon mountains/waves, hero emblem)
        body.append(f'  <circle cx="{w * 0.76:.1f}" cy="{h * 0.28:.1f}" r="{min(w, h) * 0.14:.1f}" fill="#f59e0b" fill-opacity="0.85"/>')
        body.append(f'  <path d="M 0 {h * 0.76:.1f} L {w * 0.24:.1f} {h * 0.42:.1f} L {w * 0.48:.1f} {h * 0.70:.1f} L {w * 0.72:.1f} {h * 0.36:.1f} L {w} {h * 0.68:.1f} L {w} {h} L 0 {h} Z" fill="#1e3a5f"/>')
        body.append(f'  <path d="M 0 {h * 0.84:.1f} Q {w * 0.25:.1f} {h * 0.70:.1f} {w * 0.5:.1f} {h * 0.82:.1f} T {w} {h * 0.78:.1f} L {w} {h} L 0 {h} Z" fill="#0f766e"/>')

    body.append("</svg>")
    return _sanitize_svg("\n".join(body))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("fix", "image", "story", "captions"):
        s = sub.add_parser(cmd)
        s.add_argument("prompt")
    for cmd in ("story", "captions"):
        sub.choices[cmd].add_argument("--seconds", type=int, default=12)
        sub.choices[cmd].add_argument("--narration")
        sub.choices[cmd].add_argument("--pace", choices=["auto", "fast", "cinematic", "slow"], default="auto")
    args = p.parse_args()
    if args.command == "fix":
        out = analyze_prompt(args.prompt)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "image":
        out = build_visual_spec(args.prompt)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.command == "captions":
        story = plan_story(args.prompt, seconds=args.seconds, narration=args.narration, pace=args.pace)
        print(build_webvtt(story, total_seconds=story["seconds"]))
    else:
        out = plan_story(args.prompt, seconds=args.seconds, narration=args.narration, pace=args.pace)
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
