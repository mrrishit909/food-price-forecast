"""Step 1: the FAO Food Price Index and the US consumer price indices for food.

    ./venv/bin/python download.py   -> data/food_price_indices_data.csv  CPIUFDSL.csv  CUSR0000SAF11.csv  CPIAUCSL.csv, results/pull.json

FAO, Food Price Index (FFPI), monthly since January 1990, 2014-2016 = 100, with its five commodity groups (meat, dairy, cereals, oils, sugar): https://www.fao.org/worldfoodsituation/foodpricesindex/en/ (file food_price_indices_data.csv, which FAO replaces every month; the 3 October 2026 file
runs to September 2026). FAO's Statistical Database Terms of Use put its datasets under CC BY 4.0 unless the dataset's page says otherwise, with additional terms (no use in the promotion of a commercial enterprise); the FFPI page states no other licence. Cite: FAO, Food Price Index. FRED
(Federal Reserve Bank of St. Louis; source US Bureau of Labor Statistics): CPIUFDSL, the consumer price index for food, CUSR0000SAF11, food at home, and CPIAUCSL, all items, all urban consumers, seasonally adjusted. The files are fetched, never committed; results/pull.json has their checksums.
"""
import hashlib
import json
import ssl
import time
import urllib.request
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
FILES = {"food_price_indices_data.csv": "https://www.fao.org/media/docs/worldfoodsituationlibraries/wfs-library/food_price_indices_data.csv?download=true"}
FILES.update({f"{s}.csv": f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}" for s in ("CPIUFDSL", "CUSR0000SAF11", "CPIAUCSL")})
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    info = {"pulled": date.today().isoformat(), "files": {}}
    for name, url in FILES.items():
        for attempt in range(4):
            try:
                raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-portfolio (Rishit Raj Mathur)"} if "fao.org" in url else {}), context=CTX, timeout=60).read(); break          # FRED stalls on a custom User-Agent header, FAO refuses the default one
            except OSError:
                if attempt == 3: raise
                time.sleep(5)
        (HERE / "data" / name).write_bytes(raw)
        info["files"][name] = {"url": url, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v["bytes"] for k, v in info["files"].items()}))


if __name__ == "__main__":
    main()
