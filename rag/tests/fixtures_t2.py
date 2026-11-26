"""A miniature Enginuity Task 2 corpus (3 figures, 3 tables) with a page map, built in a temp dir."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

LONG_CAPTION = ("Exploded parts view of the cylinder block assembly for the diesel engine. Labels: CYLINDER BLOCK, "
                "LINER, SEAL. Callouts 1 through 38 are visible, including items 28, 29 and 31 for the O-rings "
                "and sealing rings. Part number 8923317 appears on the block. The figure supports ordering parts.")

TSV_01_1 = "item_no\tpart_no\tdescription\tuoc\tquantity\n1\t8923317\tENGINE BLOCK,DIESEL\t\t1\n" \
           "2\t444618\tPLUG,PIPE\t\t7\n19  5104089 BOLT,SELF-LOCKING 1/4-20 X 1/2      8\n"
TSV_01_2 = "item_no\tpart_no\tdescription\tuoc\tquantity\n28\t23508383\tLINER,CYLINDER\tEA\t8\n"
TSV_02_1 = "item_no\tpart_no\tdescription\tuoc\tquantity\n1\t5102841\tPLATE,CYLINDER BLK\t\t1\n" \
           "16  79031   GASKET  1\n"


def _img(path: Path, shade: int) -> None:
    im = Image.new("RGB", (120, 160), "white")
    ImageDraw.Draw(im).rectangle((10, 10 + shade, 100, 140), outline="black", width=3)
    im.save(path)


def make_t2_corpus(data_dir: Path) -> Path:
    """Create data_dir/raw/enginuity/task-2-question-answering and return the page-map path."""
    src = data_dir / "raw" / "enginuity" / "task-2-question-answering"
    for sub in ("figures", "tables", "table_data"):
        (src / sub).mkdir(parents=True, exist_ok=True)
    _img(src / "figures" / "figure_01.png", 0)
    _img(src / "figures" / "figure_02.png", 20)
    _img(src / "figures" / "figure_03.png", 40)  # deliberately missing from the page map
    _img(src / "tables" / "table_01_1.png", 5)
    (src / "table_data" / "table_01_1.tsv").write_text(TSV_01_1, encoding="utf-8")
    (src / "table_data" / "table_01_2.tsv").write_text(TSV_01_2, encoding="utf-8")
    (src / "table_data" / "table_02_1.tsv").write_text(TSV_02_1, encoding="utf-8")
    qa = [
        {"figure": "figures/figure_01.png", "tables": ["tables/table_01_1.png", "tables/table_01_2.png"],
         "tsv": ["table_data/table_01_1.tsv", "table_data/table_01_2.tsv"], "question": "q1", "answer": "a1",
         "context": "c1 Figure 01 of 10 — Engine Figure 6. Cylinder Head"},
        {"figure": "figures/figure_02.png", "tables": ["tables/table_02_1.png"],
         "tsv": ["table_data/table_02_1.tsv"], "question": "q2", "answer": "a2", "context": "c2"},
    ]
    (src / "qa_dataset.json").write_text(json.dumps(qa), encoding="utf-8")
    mapping = {
        "figures": {
            "figure_01": {"document_id": "data-2", "page": 28, "manual_title": "Figure 3. Cylinder Block",
                          "figure_number": "3"},
            "figure_02": {"document_id": "data-2", "page": 32, "manual_title": "Figure 4. Engine End Plates",
                          "figure_number": "4"},
        },
        "tables": {
            "table_01_1": {"document_id": "data-2", "page": 29},
            "table_01_2": {"document_id": "data-2", "page": 30},
            "table_02_1": {"document_id": "data-2", "page": 33},
        },
    }
    map_path = data_dir.parent / "pages.json"
    map_path.write_text(json.dumps(mapping), encoding="utf-8")
    return map_path
