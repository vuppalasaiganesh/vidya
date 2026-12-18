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
