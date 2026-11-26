"""Try the caption prompt on a few figures before captioning them all (costs at most N calls; results cached).

    python scripts/caption_sample.py --n 3
    python scripts/caption_sample.py --figures figure_02,figure_08
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.enrich import CAPTION_PROMPT_V1, CAPTION_PROMPT_VERSION, caption_problem  # noqa: E402
from app.errors import ConfigError, UpstreamModelError  # noqa: E402
from app.ingest import load_corpus  # noqa: E402
from app.openrouter import OpenRouterClient  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--figures", help="comma-separated source stems, e.g. figure_01,figure_05")
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        client = OpenRouterClient(settings)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e.message}\n  Fix: {e.fix}", file=sys.stderr)
        return 2
    figures = [u for u in load_corpus("enginuity-t2", settings).units if u.type == "figure"]
    if args.figures:
        wanted = {f.strip() for f in args.figures.split(",")}
        figures = [u for u in figures if u.meta["source_item"].split("/")[-1] in wanted]
    else:
        figures = figures[: args.n]

    print(f"Prompt {CAPTION_PROMPT_VERSION}, model {settings.vision_model}\n")
    for u in figures:
        print(f"== {u.meta['source_item']} -> {u.provenance.unit_id} ({u.meta.get('manual_title')})")
        try:
            cap = client.caption_image(settings.data_dir / u.artefact_path, CAPTION_PROMPT_V1, CAPTION_PROMPT_VERSION)
        except UpstreamModelError as e:
            print(f"   FAILED: {e.message}\n   Fix: {e.fix}\n")
            continue
        verdict = caption_problem(cap.text) or "OK"
        print(f"   model={cap.model} cached={cap.cached} words={len(cap.text.split())} verdict={verdict}")
        print(f"   {cap.text}\n")
    print(f"Model calls made: {client.stats()['total_calls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
