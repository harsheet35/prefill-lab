"""Deterministic synthetic multilingual multi-turn assistant workload generator.

Generates reproducible Poisson arrival traces across three regimes:
- short: interactive short-prompt assistant turns (low prefill, short-medium output)
- long:  long-context document/history turns (heavy prefill)
- mixed: realistic assistant traffic where ~25% long prompts collide with ~75% short turns

Supports an optional real tokenizer callback so cross-language prompt lengths
(English, Hindi, Tamil, Hinglish, Japanese, Spanish) are calibrated in true model
tokens rather than a Latin-biased character heuristic.

All prompts are 100% synthetic and public.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Literal

Regime = Literal["short", "long", "mixed"]

SHARED_SYSTEM_PROMPT = (
    "You are a concise, accurate multilingual assistant helping users with daily tasks, "
    "summarization, translation, and structured planning. Answer directly in the user's "
    "preferred language without filler. Preserve names, numbers, and dates accurately. "
    "When context is long, extract only the key facts requested."
)

SHORT_PROMPTS: list[tuple[str, str]] = [
    ("en", "Give me a 3-bullet summary of why HBM bandwidth limits LLM token decoding."),
    ("hi", "मुझे एक छोटे पैराग्राफ में समझाएं कि रेलवे रिजर्वेशन में वेटलिस्ट कैसे काम करती है।"),
    ("hinglish", "Bhai kal morning 6am Bengaluru airport jana hai, checklist bana do short me."),
    ("ta", "தினமும் 30 நிமிடம் நடப்பதால் கிடைக்கும் 3 முக்கிய நன்மைகளை சுருக்கமாக சொல்லுங்கள்."),
    ("es", "Resume en tres puntos la diferencia entre latencia del primer token y rendimiento total."),
    ("ja", "GPUのメモリ帯域幅が推論速度に与える影響を3行で説明してください。"),
    ("en", "Convert 420 compute units at $0.10/unit into monthly budget and give 2 pacing tips."),
    ("hi", "कम बजट में 2 दिन के मैसूर ट्रिप का संक्षिप्त प्लान बनाइए।"),
    ("hinglish", "Python asyncio me semaphore aur queue ka practical difference 4 lines me batao."),
    ("ta", "புதிய மொழி கற்றுக்கொள்ள தினமும் செய்யக்கூடிய 3 எளிய பயிற்சிகளை கூறுங்கள்."),
]

LONG_DOCUMENT_PARAGRAPHS: list[tuple[str, str]] = [
    (
        "en",
        (
            "Quarterly transit operations digest: commuter rail ridership rose 11.4% "
            "year-over-year across suburban corridors while bus punctuality improved from "
            "81.2% to 86.7% after signal priority rollout on twelve arterial intersections. "
            "Maintenance teams reduced wheel-flat delays by installing trackside acoustic "
            "sensors at depot entries. Peak-hour crowding remains concentrated between "
            "08:15 and 09:45 on eastbound express services."
        ),
    ),
    (
        "hi",
        (
            "शहरी जल प्रबंधन रिपोर्ट: पिछले मानसून के दौरान वर्षा जल संचयन इकाइयों की संख्या में "
            "28 प्रतिशत वृद्धि दर्ज की गई। झील पुनर्जीवन परियोजनाओं ने भूजल स्तर को तीन वार्डों में "
            "औसतन 1.4 मीटर ऊपर लाया। हालांकि पुरानी पाइपलाइनों में रिसाव के कारण वितरण हानि अभी "
            "भी 19 प्रतिशत के आसपास है, जिसे स्मार्ट फ्लो मीटर लगाकर कम करने की योजना है।"
        ),
    ),
    (
        "hinglish",
        (
            "Community library renovation notes: second floor reading room me 45 new study desks "
            "aur quiet power pods add kiye gaye hain. Weekend workshops ab multilingual coding "
            "aur local history sessions cover karengi. Old archive shelves ko climate-controlled "
            "storage me shift karne ka kaam next month complete hoga, aur digital catalog search "
            "fast banane ke liye full-text indexing enable ki ja rahi hai."
        ),
    ),
    (
        "ta",
        (
            "நகர்ப்புற மின்சார பேருந்து திட்ட அறிக்கை: முதல் கட்டத்தில் 120 மின்சார பேருந்துகள் "
            "அறிமுகப்படுத்தப்பட்டு தினசரி 94,000 பயணிகளுக்கு சேவை வழங்கப்பட்டது. விரைவு சார்ஜிங் "
            "நிலையங்கள் நான்கு முக்கிய பணிமனைகளில் அமைக்கப்பட்டுள்ளன. டீசல் செலவு ஆண்டுக்கு "
            "சுமார் 18 கோடி ரூபாய் குறைந்துள்ளது."
        ),
    ),
]

# Approximate chars-per-token priors by script family when no real HF tokenizer is supplied.
# Indic scripts tokenize into significantly more BPE tokens per character than Latin text.
_CHARS_PER_TOKEN_BY_LANG: dict[str, float] = {
    "en": 4.0,
    "es": 3.8,
    "hinglish": 3.6,
    "ja": 1.6,
    "hi": 1.5,
    "ta": 1.3,
}


@dataclass(frozen=True)
class WorkloadItem:
    request_id: str
    arrival_offset_s: float
    prompt_class: Literal["short", "long"]
    language: str
    messages: list[dict[str, str]]
    approx_prompt_tokens: int
    max_tokens: int


def estimate_tokens_script_aware(text: str, language: str = "en") -> int:
    """Fallback token estimator accounting for Latin vs. Indic/CJK BPE fertility."""
    ratio = _CHARS_PER_TOKEN_BY_LANG.get(language, 3.0)
    return max(1, round(len(text) / ratio))


def workload_sha256(items: list[WorkloadItem]) -> str:
    """Stable SHA-256 fingerprint of an exact arrival trace + prompt sequence."""
    canonical = json.dumps([asdict(item) for item in items], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_long_prompt(
    rng: random.Random,
    target_prompt_tokens: int,
    token_counter: Callable[[str, str], int],
) -> tuple[str, str]:
    lang, _base_para = rng.choice(LONG_DOCUMENT_PARAGRAPHS)
    # Prefer same-language paragraphs so language buckets stay clean for cross-language analysis.
    same_lang = [p for lg, p in LONG_DOCUMENT_PARAGRAPHS if lg == lang]
    chunks: list[str] = []
    section = 1
    while token_counter("\n".join(chunks), lang) < target_prompt_tokens:
        para = rng.choice(same_lang) if same_lang else rng.choice(LONG_DOCUMENT_PARAGRAPHS)[1]
        chunks.append(f"[Section {section}] {para}")
        section += 1
    body = "\n".join(chunks)
    question = (
        f"Using the {section - 1} sections above, list the top 4 operational bottlenecks "
        "and cite their section numbers concisely."
    )
    return lang, f"{body}\n\n{question}"


def generate_workload(
    *,
    regime: Regime = "mixed",
    num_requests: int = 24,
    qps: float = 2.0,
    seed: int = 42,
    long_ratio: float = 0.25,
    long_prompt_tokens: int = 1800,
    short_max_tokens: int = 64,
    long_max_tokens: int = 96,
    use_shared_system_prompt: bool = True,
    token_counter: Callable[[str, str], int] | None = None,
) -> list[WorkloadItem]:
    """Generate a deterministic list of timestamped multilingual chat requests."""
    if num_requests <= 0:
        raise ValueError("num_requests must be > 0")
    if qps <= 0:
        raise ValueError("qps must be > 0")

    counter = token_counter or estimate_tokens_script_aware
    rng = random.Random(seed)
    items: list[WorkloadItem] = []
    t = 0.0

    for idx in range(num_requests):
        if idx > 0:
            t += rng.expovariate(qps)

        if regime == "short":
            prompt_class: Literal["short", "long"] = "short"
        elif regime == "long":
            prompt_class = "long"
        else:
            prompt_class = "long" if rng.random() < long_ratio else "short"

        if prompt_class == "short":
            lang, user_text = rng.choice(SHORT_PROMPTS)
            max_tokens = short_max_tokens
        else:
            lang, user_text = _build_long_prompt(
                rng,
                target_prompt_tokens=long_prompt_tokens,
                token_counter=counter,
            )
            max_tokens = long_max_tokens

        messages: list[dict[str, str]] = []
        if use_shared_system_prompt:
            messages.append({"role": "system", "content": SHARED_SYSTEM_PROMPT})
        messages.append({"role": "user", "content": user_text})

        full_text = "\n".join(m["content"] for m in messages)
        items.append(
            WorkloadItem(
                request_id=f"req-{idx:04d}",
                arrival_offset_s=round(t, 4),
                prompt_class=prompt_class,
                language=lang,
                messages=messages,
                approx_prompt_tokens=counter(full_text, lang),
                max_tokens=max_tokens,
            )
        )

    return items
