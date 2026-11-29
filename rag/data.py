"""Download the ROME open data, keep domains M and K, clean them and build chunks.

Run:  uv run python -m rag.data
"""
import io
import json
import re
import zipfile

import requests

from rag.config import CHUNKS_PATH, DOMAINS, FICHES_PATH, PROCESSED_DIR, RAW_DIR, ROME_ZIP_URL

FICHES_FILE = "unix_fiche_emploi_metier_v462.json"  # name inside the zip (version 62)
DOMAINS_FILE = "unix_arborescence_principale_v462.json"


# ----------------------------------------------------------------------------
# 1. Download
# ----------------------------------------------------------------------------
def download() -> None:
    """Download the official zip once and extract it into data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if (RAW_DIR / FICHES_FILE).exists():
        print("Raw data already present, skipping download.")
        return
    print(f"Downloading {ROME_ZIP_URL} ...")
    response = requests.get(ROME_ZIP_URL, timeout=120)
    response.raise_for_status()
    zipfile.ZipFile(io.BytesIO(response.content)).extractall(RAW_DIR)


def read_json(name: str):
    """The France Travail files are encoded in ISO-8859-15 (latin-9), not UTF-8.
    (latin-9 rather than cp1252: byte 0xBD must become 'œ', as in 'mettre en œuvre')."""
    raw = (RAW_DIR / name).read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(raw.decode("iso-8859-15"))


# ----------------------------------------------------------------------------
# 2. Cleaning
# ----------------------------------------------------------------------------
def clean_text(text: str | None) -> str:
    """Normalise whitespace and odd characters; None becomes an empty string."""
    if not text:
        return ""
    text = text.replace(" ", " ").replace(" ", " ").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def labels(items: list[dict]) -> list[str]:
    """Return the unique, cleaned 'libelle' of a list of items, keeping order."""
    seen, out = set(), []
    for item in items:
        label = clean_text(item.get("libelle"))
        if label and label not in seen:
            seen.add(label)
            out.append(label)
    return out


def load_domain_names() -> dict[str, str]:
    """Map a 3-character code (e.g. 'M18') to its professional domain name."""
    tree = read_json(DOMAINS_FILE)["arbo_principale"]
    names = {}
    for big in tree:
        names[big["code_metier"]] = clean_text(big["libelle"])
        for dom in big["liste_domaine_prof"]:
            names[dom["code_metier"]] = clean_text(dom["libelle"])
    return names


def clean_fiche(raw: dict, domain_names: dict[str, str]) -> dict:
    """Turn one raw job sheet into a flat, easy-to-use record."""
    code = raw["rome"]["code_rome"]
    comp = raw["competences"]
    return {
        "code": code,
        "title": clean_text(raw["rome"]["intitule"]),
        "big_domain": domain_names.get(code[0], ""),
        "domain": domain_names.get(code[:3], ""),
        "appellations": labels(raw["appellations"]),
        "definition": clean_text(raw["definition"]),
        "access": clean_text(raw["acces_metier"]),
        # savoir-faire are grouped by "enjeu" (stake), we keep that grouping
        "savoir_faire": {
            clean_text(e["libelle"]): labels(e["items"]) for e in comp["savoir_faire"]["enjeux"]
        },
        "savoir_etre": [x for e in comp["savoir_etre_professionnel"]["enjeux"] for x in labels(e["items"])],
        "savoirs": {clean_text(c["libelle"]): labels(c["items"]) for c in comp["savoirs"]["categories"]},
        "contexts": {clean_text(c["libelle"]): labels(c["items"]) for c in raw["contextes_travail"]},
        "sectors": [clean_text(s["libelle"]) for s in raw["secteurs_activite"]],
        # "M1802 - Expert ..." -> {"code": "M1802", "title": "Expert ..."}
        "mobilities": [
            {"code": m["rome_cible"].split(" - ", 1)[0], "title": clean_text(m["rome_cible"].split(" - ", 1)[1])}
            for m in sorted(raw["mobilites"], key=lambda m: m["ordre_mobilite"])
        ],
    }


# ----------------------------------------------------------------------------
# 3. Chunking: one chunk per section of a job sheet
# ----------------------------------------------------------------------------
def grouped(d: dict[str, list[str]]) -> str:
    """Render {group: [items]} as readable lines."""
    return "\n".join(f"- {group} : {'; '.join(items)}" for group, items in d.items() if items)


def make_chunks(f: dict) -> list[dict]:
    """Split a job sheet into sections. Every chunk starts with the job title
    so that it still makes sense when read alone by the retriever or the LLM."""
    header = f"Métier : {f['title']} (code ROME {f['code']}) — domaine : {f['domain']}\n"
    sections = {
        "presentation": f"Autres appellations : {'; '.join(f['appellations'])}\nDéfinition : {f['definition']}",
        "acces": f"Accès au métier : {f['access']}",
        "savoir_faire": f"Savoir-faire (compétences techniques) :\n{grouped(f['savoir_faire'])}",
        "savoirs": (
            f"Savoirs (connaissances, certifications) :\n{grouped(f['savoirs'])}\n"
            f"Savoir-être professionnels : {'; '.join(f['savoir_etre'])}"
        ),
        "contextes": (
            f"Contextes de travail :\n{grouped(f['contexts'])}\n"
            f"Secteurs d'activité : {'; '.join(f['sectors'])}"
        ),
        "mobilites": "Mobilités professionnelles possibles (évolutions, reconversions) : "
        + "; ".join(f"{m['title']} ({m['code']})" for m in f["mobilities"]),
    }
    chunks = []
    for name, body in sections.items():
        # Only list-like sections are split; the 9 very long "presentation" chunks are
        # simply truncated to 512 tokens by the embedding model (documented in the data card).
        parts = split_long(body) if name in ("savoir_faire", "savoirs") else [body]
        for i, part in enumerate(parts):
            chunks.append({
                "chunk_id": f"{f['code']}#{name}" + (f"_{i + 1}" if i else ""),
                "code": f["code"],
                "title": f["title"],
                "domain": f["code"][0],
                "section": name,
                "text": header + part,
            })
    return chunks


MAX_CHARS = 1200  # ~350 tokens: stays under the 512-token limit of the embedding model


def split_long(body: str) -> list[str]:
    """Keep short sections whole; pack long ones line by line into parts <= MAX_CHARS.
    The first line (section title) is repeated in each part to keep context."""
    if len(body) <= MAX_CHARS:
        return [body]
    title, *lines = body.split("\n")
    parts, current = [], title
    for line in lines:
        if len(current) + len(line) > MAX_CHARS and current != title:
            parts.append(current)
            current = title + " (suite)"
        current += "\n" + line[:MAX_CHARS]
    parts.append(current)
    return parts


def main() -> None:
    download()
    domain_names = load_domain_names()
    raw_fiches = read_json(FICHES_FILE)
    fiches = [clean_fiche(r, domain_names) for r in raw_fiches if r["rome"]["code_rome"][0] in DOMAINS]
    fiches.sort(key=lambda f: f["code"])
    # Remember which mobility targets are outside our corpus (useful for the agent)
    in_corpus = {f["code"] for f in fiches}
    for f in fiches:
        for m in f["mobilities"]:
            m["in_corpus"] = m["code"] in in_corpus

    chunks = [c for f in fiches for c in make_chunks(f)]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FICHES_PATH.write_text(json.dumps(fiches, ensure_ascii=False, indent=1), encoding="utf-8")
    with CHUNKS_PATH.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(raw_fiches)} job sheets in ROME, kept {len(fiches)} (domains {DOMAINS}), {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
