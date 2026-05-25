import re
import json
import random
import os
import hashlib
import nltk
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict
from tqdm import tqdm

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)


#  CONFIG

@dataclass
class PipelineConfig:
    window_size: int = 20
    stride:      int = 15
    min_sent_chars: int = 15
    max_sent_chars: int = 512
    wiki_en_articles: int = 15000
    wiki_tr_articles: int = 5000
    min_sections: int = 2
    min_section_chars: int = 200
    output_dir:  str   = "data/"
    train_ratio: float = 0.80
    val_ratio:   float = 0.10
    random_seed: int   = 42


CFG = PipelineConfig()


#  VERİ YAPISI

@dataclass
class Segment:
    sentences:   List[str]
    pair_labels: List[int]
    source:      str
    language:    str
    doc_id:      str

    def __post_init__(self):
        assert len(self.pair_labels) == len(self.sentences) - 1
        assert len(self.sentences) >= 2


#  YARDIMCI FONK

def make_doc_id(prefix: str, key: str) -> str:
    slug = re.sub(r"[^a-z0-9]", "_", key.lower())[:30]
    h    = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{slug}_{h}"


def split_sentences(text: str, language: str = "en") -> List[str]:
    lang = "turkish" if language == "tr" else "english"
    raw  = nltk.sent_tokenize(text, language=lang)
    result = []
    for s in raw:
        s = s.strip()
        if not (CFG.min_sent_chars <= len(s) <= CFG.max_sent_chars):
            continue
        if re.match(r"^[\d\(\).,;\s]+$", s):
            continue
        words = s.split()
        real_words = [w for w in words if re.search(r"[a-zA-ZğüşıöçĞÜŞİÖÇ]{3,}", w)]
        if len(words) >= 3 and len(real_words) / len(words) < 0.40:
            continue
        colon_words = sum(1 for w in words if w.endswith(":"))
        if colon_words >= 2 and colon_words / len(words) > 0.35:
            continue

        if (re.search(r":\s", s)
                and re.search(r"\b(Press|Verlag|Publishing|Editions|Yayınları)\b", s)
                and not re.search(r"\b(is|are|was|were|has|have|bir|ve|olan|için)\b",
                                  s, re.IGNORECASE)):
            continue
        result.append(s)
    return result


def clean_wiki_text(text: str) -> str:
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[[^\]]+\]\]",                  r"",   text)
    text = re.sub(r"\{\{[^}]*\}\}",                   r"",   text)
    text = re.sub(r"<[^>]+>",                         r"",   text)
    text = re.sub(r"\b(thumb|right|left|center|upright|frameless|frame)\b", "", text)
    text = re.sub(r" {2,}",                           r" ",  text)

    lines = text.splitlines()
    clean_lines = []
    for line in lines:
        stripped = line.strip()

        words = stripped.split()
        if len(words) >= 4:
            cap_words = sum(1 for w in words if w and w[0].isupper())
            if (cap_words / len(words) > 0.60
                    and not re.search(r"[.!?]", stripped)
                    and not re.search(r"\b(is|are|was|were|has|have|had|"
                                      r"bir|ve|ile|de|da|bu|için)\b",
                                      stripped, re.IGNORECASE)):
                continue
        clean_lines.append(line)
    text = "\n".join(clean_lines)

    return text.strip()


_DISAMBIG_PATTERNS = re.compile(
    r"(\bmay refer to\b|"
    r"\bcan refer to\b|"
    r"\bfollowing.*\blist\b|"
    r"şu anlamlara gelebilir|"
    r"aşağıdaki anlamlara|"
    r"anlam ayrımı|"
    r"#REDIRECT|"
    r"\{\{disambig\}\}|"
    r"\{\{dab\}\})",
    re.IGNORECASE,
)

_LIST_PAGE_PATTERNS = re.compile(
    r"^(List of |Index of |Outline of |Glossary of |"
    r"Liste |Listesi |Kategorisi )",
    re.IGNORECASE,
)

_CATEGORY_LINE = re.compile(
    r"^(Category:|Categories:|[A-Z][a-z]+ (of|in|from|by) [A-Z])",
)

_REPETITIVE_PREFIX = re.compile(
    r"^(Comic title:|Episode:|Chapter:|Issue:|Season \d|Vol\.|Track \d|#\d)",
    re.IGNORECASE,
)

_MIN_TEXT_LEN = 600


def is_junk_article(title: str, text: str, language: str = "en") -> bool:
    if len(text) < _MIN_TEXT_LEN:
        return True

    if re.search(r"\(anlam ayrımı\)|\(disambiguation\)|\(listesi\)", title, re.IGNORECASE):
        return True

    if _LIST_PAGE_PATTERNS.match(title):
        return True

    if _DISAMBIG_PATTERNS.search(text[:400]):
        return True

    lines = [l.strip() for l in text.splitlines() if l.strip()]

    if len(lines) >= 5:
        short_lines = sum(1 for l in lines if len(l) < 60)
        threshold   = 0.85 if language == "tr" else 0.70
        if short_lines / len(lines) > threshold:
            return True

        sample       = lines[:20]
        prefix_lines = sum(1 for l in sample if _REPETITIVE_PREFIX.match(l))
        if len(sample) >= 5 and prefix_lines / len(sample) > 0.30:
            return True

    return False


SKIP_SECTIONS = {
    # EN
    "references", "see also", "external links", "notes", "bibliography",
    "further reading", "footnotes", "citations", "sources", "works cited",
    "gallery", "awards", "awards and nominations", "discography", "filmography",
    "videography", "selected works", "selected bibliography",
    # TR
    "kaynakça", "ayrıca bakınız", "dış bağlantılar", "notlar", "dipnotlar",
    "kaynaklar", "bibliyografya", "galeri", "ödüller", "filmografi", "diskografi",
    "seçilmiş eserler", "dış kaynaklar",
}

_HEADING_RE = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$")


def parse_wikipedia_sections(raw_text: str) -> List[Tuple[str, str]]:
    text  = clean_wiki_text(raw_text)
    lines = text.splitlines()

    sections: List[Tuple[str, str]] = []
    current_title  = "__intro__"
    current_lines: List[str] = []

    def flush():
        content = " ".join(current_lines).strip()
        if len(content) >= CFG.min_section_chars:
            if current_title.lower() not in SKIP_SECTIONS:
                sections.append((current_title, content))
        current_lines.clear()

    prev_blank = True

    for line in lines:
        stripped = line.strip()

        if not stripped:
            prev_blank = True
            continue

        is_heading = (
            prev_blank
            and 3 <= len(stripped) <= 60
            and not re.search(r"[.,:;!?()]", stripped)
            and re.match(r"[A-ZÇĞİÖŞÜa-z\u00C0-\u024F]", stripped)
            and not re.match(r"^\d", stripped)
            and len(stripped.split()) <= 6
        )

        if is_heading:
            flush()
            current_title = stripped
        else:
            current_lines.append(stripped)

        prev_blank = False

    flush()
    return sections


#  SEGMENT ÜRETME

def build_segments(
    sections: List[Tuple[str, str]],
    source:   str,
    language: str,
    doc_id:   str,
) -> List[Segment]:

    all_sentences:    List[str] = []
    all_section_idxs: List[int] = []

    for sec_idx, (_, text) in enumerate(sections):

        sents = split_sentences(text, language)
        if len(sents) < 2:
            continue

        for s in sents:
            all_sentences.append(s)
            all_section_idxs.append(sec_idx)

    if len(all_sentences) < 4:
        return []

    all_pair_labels: List[int] = [
        1 if all_section_idxs[i] != all_section_idxs[i + 1] else 0
        for i in range(len(all_sentences) - 1)
    ]

    if sum(all_pair_labels) == 0:
        return []

    total = len(all_sentences)
    win   = CFG.window_size
    step  = CFG.stride

    starts = list(range(0, total - win + 1, step))
    if total >= win and (not starts or starts[-1] + win < total):
        starts.append(total - win)

    segments: List[Segment] = []
    seen = set()
    for start in starts:
        if start in seen:
            continue
        seen.add(start)
        end   = start + win
        sents = all_sentences[start:end]
        plabs = all_pair_labels[start:end - 1]

        if len(plabs) > 0 and sum(plabs) / len(plabs) > 0.50:
            continue

        segments.append(Segment(
            sentences   = sents,
            pair_labels = plabs,
            source      = source,
            language    = language,
            doc_id      = doc_id,
        ))

    return segments


#  WIKIPEDIA

def collect_wikipedia(language: str, max_articles: int) -> List[Segment]:
    from datasets import load_dataset

    config  = "20231101.tr" if language == "tr" else "20231101.en"
    source  = f"wikipedia_{language}"

    print(f"[Wikipedia-{language.upper()}] Dataset yükleniyor (cache'den)...")
    dataset = load_dataset("wikimedia/wikipedia", config, split="train")
    print(f"[Wikipedia-{language.upper()}] {len(dataset)} makale hazır.")

    # TR Wikipedia daha küçük ve stub oranı yüksek — çarpanı büyüt
    multiplier  = 8 if language == "tr" else 5
    sample_size = min(max_articles * multiplier, len(dataset))
    dataset = dataset.shuffle(seed=42).select(range(sample_size))
    print(f"  {sample_size} makale seçildi, işleniyor...")

    segments: List[Segment] = []
    seen_ids: set = set()

    skip_counts: Dict[str, int] = {
        "too_short":    0,
        "junk":         0,
        "few_sections": 0,
        "no_segments":  0,
        "duplicate":    0,
    }

    pbar = tqdm(total=max_articles, desc=f"Wikipedia {language.upper()}")

    for article in dataset:
        if pbar.n >= max_articles:
            break

        text  = article.get("text", "")
        title = article.get("title", "")

        if len(text) < _MIN_TEXT_LEN:
            skip_counts["too_short"] += 1
            continue

        if is_junk_article(title, text, language=language):
            skip_counts["junk"] += 1
            continue

        doc_id = make_doc_id(f"wiki_{language}", title)
        if doc_id in seen_ids:
            skip_counts["duplicate"] += 1
            continue
        seen_ids.add(doc_id)

        sections = parse_wikipedia_sections(text)
        if len(sections) < CFG.min_sections:
            skip_counts["few_sections"] += 1
            continue

        segs = build_segments(sections, source=source, language=language, doc_id=doc_id)
        if not segs:
            skip_counts["no_segments"] += 1
            continue

        segments.extend(segs)
        pbar.update(1)

    pbar.close()

    total_skipped = sum(skip_counts.values())
    print(f"\n[Wikipedia-{language.upper()}] {len(segments)} segment | "
          f"{pbar.n} makale kabul | {total_skipped} atlandı")
    print(f"  Atlama detayı: {skip_counts}")

    return segments


#  SAVE

def save_dataset(segments: List[Segment], output_dir: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    source_to_docs: Dict[str, set] = {}
    for seg in segments:
        source_to_docs.setdefault(seg.source, set()).add(seg.doc_id)

    train_ids: set = set()
    val_ids:   set = set()
    test_ids:  set = set()

    rng = random.Random(CFG.random_seed)
    for source, id_set in source_to_docs.items():
        id_list = sorted(id_set)
        rng.shuffle(id_list)
        n     = len(id_list)
        t_end = int(n * CFG.train_ratio)
        v_end = int(n * (CFG.train_ratio + CFG.val_ratio))
        train_ids.update(id_list[:t_end])
        val_ids.update(id_list[t_end:v_end])
        test_ids.update(id_list[v_end:])

    splits = {
        "train": [s for s in segments if s.doc_id in train_ids],
        "val":   [s for s in segments if s.doc_id in val_ids],
        "test":  [s for s in segments if s.doc_id in test_ids],
    }

    all_stats: Dict = {}

    for name, segs in splits.items():
        path = os.path.join(output_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for seg in segs:
                f.write(json.dumps(asdict(seg), ensure_ascii=False) + "\n")

        total_pairs  = sum(len(s.pair_labels) for s in segs)
        total_bounds = sum(sum(s.pair_labels) for s in segs)
        ratio        = total_bounds / total_pairs if total_pairs else 0

        sources:   Dict[str, int] = {}
        languages: Dict[str, int] = {}
        for s in segs:
            sources[s.source]     = sources.get(s.source, 0)     + 1
            languages[s.language] = languages.get(s.language, 0) + 1

        all_stats[name] = {
            "n_segments":     len(segs),
            "n_pairs":        total_pairs,
            "n_boundaries":   total_bounds,
            "boundary_ratio": round(ratio, 6),
            "sources":        sources,
            "languages":      languages,
        }

        print(
            f"[{name.upper():5}] {len(segs):6} segment | "
            f"{total_pairs:7} çift | "
            f"boundary: {ratio:.2%} | "
            f"dil: {languages}"
        )

    stats_path = os.path.join(output_dir, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    print(f"\n[Stats] → {stats_path}")


def print_sample_boundaries(segments: List[Segment], n: int = 5) -> None:
    print("\n── Örnek boundary çiftleri (elle kontrol et) ──")
    shown = 0
    for seg in segments:
        if shown >= n:
            break
        for i, label in enumerate(seg.pair_labels):
            if label == 1:
                print(f"\n  [{seg.source} | {seg.doc_id[:35]}]")
                print(f"  Önce : {seg.sentences[i][:110]}")
                print(f"  Sonra: {seg.sentences[i+1][:110]}")
                shown += 1
                break
    print("─" * 50)



#  MAIN

if __name__ == "__main__":
    random.seed(CFG.random_seed)

    ALL: List[Segment] = []
    ALL += collect_wikipedia(language="en", max_articles=CFG.wiki_en_articles)
    ALL += collect_wikipedia(language="tr", max_articles=CFG.wiki_tr_articles)

    total_pairs  = sum(len(s.pair_labels) for s in ALL)
    total_bounds = sum(sum(s.pair_labels) for s in ALL)

    print(f"\n{'─'*55}")
    print(f"  Toplam segment  : {len(ALL):,}")
    print(f"  Toplam çift     : {total_pairs:,}")
    print(f"  Boundary oranı  : {total_bounds/total_pairs:.2%}" if total_pairs else "")

    lang_counts: Dict[str, int] = {}
    for s in ALL:
        lang_counts[s.language] = lang_counts.get(s.language, 0) + 1
    print(f"  Dil dağılımı    : {lang_counts}")
    print(f"{'─'*55}\n")

    print_sample_boundaries(ALL, n=5)

    save_dataset(ALL, output_dir=CFG.output_dir)
    print("\n  Bitti.")
