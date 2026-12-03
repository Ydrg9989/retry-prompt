#!/usr/bin/env python
"""Fetch the encyclopedia texts of the condition that shows a text on the problem's subject instead of the attempt
(experiment file encyclopedia_text.yaml): plain-text extracts of English Wikipedia articles on the subject of each
task family, with title, revision id and timestamp, so the exact texts can be cited and released (CC BY-SA 4.0).
Reference sections are cut. Run once; the request builder reads the stored files.

    python scripts/fetch_encyclopedia.py            # writes configs/encyclopedia/<family>.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "configs" / "encyclopedia"
API = "https://en.wikipedia.org/w/api.php"
# competition mathematics; physics, chemistry and biology (the multiple-choice benchmarks' core); logic puzzles
TITLES = {
    "math": ["Combinatorics", "Number theory", "Euclidean geometry", "Probability theory", "Polynomial",
             "Modular arithmetic", "Triangle", "Binomial coefficient", "Generating function",
             "Inequality (mathematics)"],
    "mc": ["Quantum mechanics", "Organic chemistry", "Molecular biology", "Thermodynamics", "Electromagnetism",
           "Genetics", "Special relativity", "Chemical kinetics", "Cell (biology)", "Spectroscopy"],
    "puzzle": ["Mathematical logic", "Knights and Knaves", "Zebra Puzzle", "Constraint satisfaction problem",
               "Propositional calculus", "Boolean satisfiability problem", "Truth table", "Deductive reasoning",
               "Logical connective", "Raymond Smullyan"],
}  # fmt: skip
END_SECTIONS = re.compile(r"\n==\s*(See also|Notes|References|Citations|Sources|Further reading|External links|"
                          r"Bibliography|Footnotes)\s*==.*", re.S)  # fmt: skip


def clean(extract: str) -> str:
    """The article's prose: reference sections cut, section headings kept as plain lines, blank runs collapsed."""
    text = END_SECTIONS.sub("", extract)
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fetch(title: str) -> dict:
    query = {"action": "query", "prop": "extracts|revisions", "rvprop": "ids|timestamp", "explaintext": 1,
             "redirects": 1, "titles": title, "format": "json"}  # fmt: skip
    request = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(query)}", headers={"User-Agent": "research-text-fetch/1.0"}
    )
    for wait in (5, 30, 90):  # the API answers 429 to quick successive requests
        time.sleep(wait)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                page = next(iter(json.load(response)["query"]["pages"].values()))
            break
        except urllib.error.HTTPError as err:
            if err.code != 429:
                raise
    else:
        raise SystemExit(f"{title}: still rate-limited after three tries")
    text = clean(page["extract"])
    return {"title": page["title"], "revid": page["revisions"][0]["revid"], "timestamp": page["revisions"][0]["timestamp"],
            "url": f"https://en.wikipedia.org/w/index.php?oldid={page['revisions'][0]['revid']}",
            "license": "CC BY-SA 4.0", "n_chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "text": text}  # fmt: skip


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sums = []
    for family, titles in TITLES.items():
        articles = [fetch(t) for t in titles]
        short = [a["title"] for a in articles if a["n_chars"] < 3000]
        if short:
            raise SystemExit(f"{family}: too little text in {short}")
        path = OUT / f"{family}.json"
        path.write_text(json.dumps(articles, indent=1, ensure_ascii=False))
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
        print(family, [(a["title"], a["n_chars"]) for a in articles])
    (OUT / "SHA256SUMS").write_text("".join(sums))
    return 0


if __name__ == "__main__":
    sys.exit(main())
