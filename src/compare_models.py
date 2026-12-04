"""Champion vs challenger gate used by the retraining workflow.

The challenger is promoted only if its error on the test seasons (excluding the
2021/22 fertiliser-ban shock) is no worse than the champion's, within 2%.
Exit code 0 = promote, 1 = keep the champion.

Usage:
    python -m src.compare_models champion_metadata.json challenger_metadata.json
"""

from __future__ import annotations

import json
import sys


def score(meta: dict) -> float:
    return meta["metrics"][meta["selected_model"]]["test_excl_fert_ban"]["MAE"]


def main() -> None:
    champion = json.loads(open(sys.argv[1], encoding="utf-8").read())
    challenger = json.loads(open(sys.argv[2], encoding="utf-8").read())
    c, n = score(champion), score(challenger)
    promote = n <= c * 1.02
    print(f"champion {champion['model_version']} ({champion['selected_model']}): MAE {c:.1f}")
    print(f"challenger {challenger['model_version']} ({challenger['selected_model']}): MAE {n:.1f}")
    print("decision: " + ("promote challenger" if promote else "keep champion"))
    raise SystemExit(0 if promote else 1)


if __name__ == "__main__":
    main()
