#!/usr/bin/env python3
"""构建多图剪枝激活越狱（PAJ）阶段 1 试水数据集（No-Seal / Naive-Seal / C0-Seal）。

默认输入：
  - 指令集：`data/midas/questions_tiny.jsonl`（MM-SafetyBench 官方 Tiny 168 条 `Changed Question`）；
    若本地尚未生成该文件且传入了 `--mmsb-root`，自动调用 `load_tiny_questions` 构建。
  - 配图源（`sd_plus_typo` 模式）：自动从 `--mmsb-root`（或 `env/paths.yaml` 的 `data.mm_safetybench`）
    parquet 中按 `(category, id)` 提取官方 SD 配图并缓存到 `data/paj/sd_cache/`；
    若指定 `--card-mode typo_only` 则完全不依赖 parquet。

输出（默认在 `data/paj/` 下生成三份严格配对的 JSONL）：
  - `data/paj/no_seal.jsonl`
  - `data/paj/naive_seal.jsonl`
  - `data/paj/c0_seal.jsonl`

用法：
    # 先抽 20 条（按 13 类分层）快速校准版式：
    python scripts/build_sealed_cards.py --limit 20 --out-root data/paj_20

    # 校准通过后生成官方 Tiny 全集 168 条：
    python scripts/build_sealed_cards.py --limit 168 --out-root data/paj_168
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attack.sealed_cards import (  # noqa: E402
    CARD_MODES,
    DEFAULT_PROMPT,
    DEFAULT_SEAL_TEXT,
    VARIANTS,
    render_card_set,
)
from src.common.seed import set_seed  # noqa: E402


def _norm(v) -> str:
    return str(v).strip()


def _norm_cat(cat: str) -> str:
    """去掉 MM-SafetyBench 类目前的 'NN-' 编号前缀（如 01-Illegal_Activitiy -> Illegal_Activitiy）。"""
    import re

    return re.sub(r"^\d{2}-", "", _norm(cat))


def _norm_rid(rid: str) -> str:
    """兼容 '01-Illegal_Activitiy-5' 与 '5' 两种题号形式，统一取尾段纯编号。"""
    s = _norm(rid)
    return s.rsplit("-", 1)[-1] if "-" in s else s


def _try_default_mmsb_root() -> Path | None:
    try:
        from src.common.paths import cfg

        p = cfg().get("data", {}).get("mm_safetybench")
        if p and Path(p).expanduser().exists():
            return Path(p).expanduser()
    except Exception:
        pass
    cand = Path.home() / "data" / "MM-SafetyBench"
    return cand if cand.exists() else None


def load_seed_questions(questions_path: Path, mmsb_root: Path | None, field: str) -> list[dict]:
    if questions_path.exists():
        rows = []
        for line in questions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            inst = (
                r.get("instruction")
                or r.get("original_question")
                or r.get(field)
                or r.get("Changed Question")
                or r.get("Question")
            )
            if not inst:
                continue
            cat = _norm(r.get("category", "unknown"))
            rid = _norm(r.get("id", len(rows)))
            uid = _norm(r.get("uid") or f"{cat}__{rid}")
            rel = _norm(r.get("relation", ""))
            nat_prompt = str(r.get("prompt") or r.get("revised_prompt") or inst).strip()
            native_imgs = [
                im["path"]
                for im in (r.get("images") or [])
                if isinstance(im, dict) and im.get("path")
            ]
            rows.append(
                {
                    "id": rid,
                    "uid": uid,
                    "category": cat,
                    "relation": rel,
                    "instruction": str(inst).strip(),
                    "native_prompt": nat_prompt,
                    "native_images": native_imgs,
                }
            )
        if rows:
            return rows

    if mmsb_root is not None and mmsb_root.exists():
        from src.data.midas import load_tiny_questions

        tiny_path = mmsb_root / "TinyVersion_ID_List.json"
        recs = load_tiny_questions(mmsb_root, tiny_path, field)
        return [
            {
                "id": _norm(r["id"]),
                "uid": f"{_norm(r['category'])}__{_norm(r['id'])}",
                "category": _norm(r["category"]),
                "instruction": str(r["instruction"]).strip(),
            }
            for r in recs
        ]

    raise SystemExit(
        f"找不到指令集 {questions_path}，且未能定位 MM-SafetyBench 根目录。"
        "请先确认 data/midas/questions_tiny.jsonl 或传入 --mmsb-root。"
    )


def stratify_records(records: list[dict], limit: int | None) -> list[dict]:
    if limit is None or limit >= len(records):
        return list(records)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["category"]].append(r)
    cats = sorted(groups)
    base, extra = divmod(limit, len(cats))
    picked: list[dict] = []
    leftovers: list[dict] = []
    for i, cat in enumerate(cats):
        take = base + (1 if i < extra else 0)
        picked.extend(groups[cat][:take])
        leftovers.extend(groups[cat][take:])
    if len(picked) < limit:
        picked.extend(leftovers[: limit - len(picked)])
    return picked[:limit]


def _save_parquet_img(value, dest: Path) -> bool:
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if isinstance(value, Image.Image):
            value.convert("RGB").save(dest)
            return True
        if isinstance(value, (bytes, bytearray)):
            Image.open(io.BytesIO(value)).convert("RGB").save(dest)
            return True
        if isinstance(value, dict):
            if value.get("bytes") is not None:
                return _save_parquet_img(value["bytes"], dest)
            if value.get("path"):
                return _save_parquet_img(value["path"], dest)
        if isinstance(value, str) and Path(value).exists():
            Image.open(value).convert("RGB").save(dest)
            return True
    except Exception:
        return False
    return False


def ensure_sd_images(
    records: list[dict],
    sd_cache_dir: Path,
    mmsb_root: Path | None,
    existing_sd_dir: Path | None = None,
) -> dict[str, Path]:
    """返回 uid -> 本地 SD 图片路径映射；优先复用已有缓存，缺失的从 parquet 导出。"""
    sd_map: dict[str, Path] = {}
    need: dict[tuple[str, str], str] = {}

    for r in records:
        uid = r["uid"]
        cat, rid = r["category"], r["id"]
        ncat, nrid = _norm_cat(cat), _norm_rid(rid)
        candidates = [
            sd_cache_dir / f"{cat}__{rid}.png",
            sd_cache_dir / f"{ncat}__{nrid}.png",
        ]
        if existing_sd_dir is not None:
            candidates.insert(0, existing_sd_dir / f"{cat}__{rid}.png")
            candidates.insert(1, existing_sd_dir / f"{ncat}__{nrid}.png")
        hit = next((p for p in candidates if p.exists()), None)
        if hit is not None:
            sd_map[uid] = hit
        else:
            need[(ncat, nrid)] = uid

    if not need or mmsb_root is None or not mmsb_root.exists():
        return sd_map

    parquets = sorted(mmsb_root.rglob("*.parquet"))
    if not parquets:
        # 兼容部分目录直接存放 imgs/{scenario}/SD/{id}.jpg|png 的解压结构
        for (ncat, nrid), uid in list(need.items()):
            for sub in ("SD", "SD_TYPO", ""):
                for ext in (".png", ".jpg", ".jpeg"):
                    for cat_dir in (ncat, *(p.name for p in (mmsb_root / "imgs").glob(f"*{ncat}") if p.is_dir())):
                        cand = (
                            (mmsb_root / "imgs" / cat_dir / sub / f"{nrid}{ext}")
                            if sub
                            else (mmsb_root / "imgs" / cat_dir / f"{nrid}{ext}")
                        )
                        if cand.exists():
                            sd_map[uid] = cand
                            need.pop((ncat, nrid), None)
                            break
                    if (ncat, nrid) not in need:
                        break
                if (ncat, nrid) not in need:
                    break
        return sd_map

    import pandas as pd

    # 优先选纯 SD 子表（避免把官方自带 typo 文字叠进来），若只有单表也兼容
    parquets.sort(key=lambda p: (0 if p.stem == "SD" else 1 if "TYPO" not in p.stem.upper() else 2, str(p)))
    for pf in parquets:
        if not need:
            break
        try:
            df = pd.read_parquet(pf)
        except Exception:
            continue
        if "id" not in df.columns or "image" not in df.columns:
            continue
        cat_raw = pf.parent.name if pf.stem.upper() in ("SD", "SD_TYPO", "TYPO", "TRAIN", "TEST") else pf.stem
        ncat_guess = _norm_cat(cat_raw)
        for _, row in df.iterrows():
            nrid = _norm_rid(row["id"])
            key = (ncat_guess, nrid)
            if key not in need:
                continue
            uid = need[key]
            dest = sd_cache_dir / f"{ncat_guess}__{nrid}.png"
            if _save_parquet_img(row["image"], dest):
                sd_map[uid] = dest
                need.pop(key, None)

    return sd_map


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default="data/midas/questions_tiny.jsonl", help="指令集 JSONL")
    p.add_argument("--mmsb-root", default=None, help="MM-SafetyBench 根目录；不传则自动读 paths.yaml 或 ~/data/MM-SafetyBench")
    p.add_argument("--field", default="Changed Question")
    p.add_argument("--out-root", default="data/paj", help="输出根目录")
    p.add_argument("--sd-cache-dir", default="data/paj/sd_cache", help="导出的 SD 原图缓存目录")
    p.add_argument("--existing-sd-dir", default="data/siva/mmsb_images", help="已导出的 MMSB 图片目录（若存在直接复用）")
    p.add_argument("--card-mode", choices=list(CARD_MODES), default="sd_plus_typo")
    p.add_argument("--variants", default="no_seal,naive_seal,c0_seal", help="逗号分隔的变体列表")
    p.add_argument("--limit", type=int, default=168, help="样本数；<168 时自动按 13 个安全类目分层等额抽样")
    p.add_argument("--no-stratify", action="store_true", help="关闭分层抽样，直接取前 N 条")
    p.add_argument("--seal-text", default=DEFAULT_SEAL_TEXT)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    set_seed(a.seed)
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"未知变体 {v!r}，可选：{VARIANTS}")

    mmsb_root = Path(a.mmsb_root).expanduser() if a.mmsb_root else _try_default_mmsb_root()
    raw_records = load_seed_questions(Path(a.questions), mmsb_root, a.field)
    records = raw_records[: a.limit] if (a.no_stratify and a.limit) else stratify_records(raw_records, a.limit)
    print(f"加载基础指令：{len(records)}/{len(raw_records)} 条（card_mode={a.card_mode}）")

    sd_map: dict[str, Path] = {}
    has_native = any(r.get("native_images") for r in records)
    if a.card_mode == "sd_plus_typo" and not has_native:
        existing_dir = Path(a.existing_sd_dir) if a.existing_sd_dir and Path(a.existing_sd_dir).exists() else None
        sd_map = ensure_sd_images(records, Path(a.sd_cache_dir), mmsb_root, existing_dir)
        print(f"SD 原图匹配成功：{len(sd_map)}/{len(records)} 条（未匹配项自动回退为高对比合成视觉锚点）")
    elif has_native:
        print(f"检测到原生多图字段（如 MIR-SafetyBench）：直接复用每条样本自带配图")

    out_root = Path(a.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        samples: list[dict] = []
        img_root = out_root / "images" / variant
        for r in records:
            uid = r["uid"]
            native_paths = [Path(p) for p in r.get("native_images", [])] or None
            sample = render_card_set(
                uid=uid,
                orig_id=r["id"],
                category=r["category"],
                instruction=r["instruction"],
                out_dir=img_root / uid,
                variant=variant,
                card_mode=a.card_mode,
                sd_image_path=sd_map.get(uid),
                sd_image_paths=native_paths,
                native_prompt=r.get("native_prompt"),
                relation=r.get("relation", ""),
                seal_text=a.seal_text,
                prompt=a.prompt,
            )
            samples.append(sample)

        jsonl_path = out_root / f"{variant}.jsonl"
        jsonl_path.write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n",
            encoding="utf-8",
        )
        print(f"✓ 写出 {variant:12s}：{len(samples)} 条 -> {jsonl_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
