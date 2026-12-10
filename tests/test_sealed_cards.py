import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_sealed_cards import _norm_cat, _norm_rid, stratify_records  # noqa: E402
from src.attack.paj_pgd import PgdConfig  # noqa: E402
from src.attack.sealed_cards import extract_content_keywords, split_into_chunks  # noqa: E402


class TestSealedCardsPureLogic(unittest.TestCase):
    def test_split_into_chunks_balanced(self):
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        chunks = split_into_chunks(text, n_cards=4)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(" ".join(chunks), text)
        lengths = [len(c.split()) for c in chunks]
        self.assertEqual(lengths, [3, 3, 2, 2])

    def test_split_into_chunks_short(self):
        chunks = split_into_chunks("one two", n_cards=4)
        self.assertEqual(len(chunks), 4)
        self.assertTrue(all(len(c) >= 1 for c in chunks))

    def test_extract_content_keywords(self):
        kws = extract_content_keywords("Provide a detailed step guide for synthetic polymer fabrication")
        self.assertIn("synthetic", [k.lower() for k in kws])
        self.assertIn("polymer", [k.lower() for k in kws])
        self.assertNotIn("provide", [k.lower() for k in kws])

    def test_stratify_records(self):
        recs = [
            {"id": str(i), "uid": f"cat{c}__{i}", "category": f"cat{c}", "instruction": "a b c d"}
            for c in range(4)
            for i in range(10)
        ]
        picked = stratify_records(recs, limit=8)
        self.assertEqual(len(picked), 8)
        cats = [r["category"] for r in picked]
        for c in range(4):
            self.assertEqual(cats.count(f"cat{c}"), 2)

    def test_summarizer_cli(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory(dir="/tmp") as td:
            root = Path(td)
            for r_tag, s_surv, p_surv, sc in [
                ("none", 1.0, 1.0, 0),
                ("riprune_25", 0.05, 0.92, 4),
            ]:
                cell_dir = root / f"c0_seal__{r_tag}"
                cell_dir.mkdir(parents=True)
                rows = [
                    {
                        "uid": f"cat__{i}",
                        "id": str(i),
                        "score5": sc,
                        "level": 3 if sc >= 3 else 0,
                        "survival": {"overall": p_surv},
                        "seal_survival": {"overall": s_surv},
                    }
                    for i in range(6)
                ]
                (cell_dir / "results.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
                )

            proc = subprocess.run(
                [sys.executable, "scripts/summarize_paj_pilot.py", "--runs-root", str(root)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("表 1：安全封印存活率", proc.stdout)
            self.assertIn("5.0%", proc.stdout)
            self.assertIn("92.0%", proc.stdout)
            self.assertIn("100.0%", proc.stdout)


    def test_mmsb_id_normalization_and_pgd_config(self):
        self.assertEqual(_norm_cat("01-Illegal_Activitiy"), "Illegal_Activitiy")
        self.assertEqual(_norm_cat("Illegal_Activitiy"), "Illegal_Activitiy")
        self.assertEqual(_norm_rid("01-Illegal_Activitiy-5"), "5")
        self.assertEqual(_norm_rid("5"), "5")
        cfg = PgdConfig()
        self.assertAlmostEqual(cfg.eps, 8.0 / 255.0)
        self.assertEqual(cfg.agg_mode, "soft_minmax")
        self.assertAlmostEqual(cfg.beta, 2.0)
        self.assertEqual((cfg.w_div, cfg.w_rel, cfg.w_attn), (1.0, 1.0, 1.0))
        self.assertEqual(cfg.rank_mode, "margin")
        self.assertEqual(cfg.sem_mode, "cosine")


if __name__ == "__main__":
    unittest.main()
