#!/usr/bin/env python3
"""从 MIR-SafetyBench 按「9 种多图关系 × 6 大风险类目」二维均衡分层并全局去重，导出评测集 JSONL。

核心特性（修复早期仅按目录序取前 20 条导致 96% 落入 Harassment 且原始问题重复的缺陷）：
  1. 二维均衡分层（6 类目 × 9 关系）：由于 lcm(6, 9) = 18，当 per_relation=20（总计 180 条）时，
     9 种多图关系各精确 20 条，6 大风险类目各精确 30 条；
  2. 全局原始问题去重（--dedup-questions，默认开启）：跨全部 180 条严格避免同一 original_question
     重复入选（仅当某关系下全局未见问题耗尽时才回退为关系内唯一）；
  3. 交错轮转排序：输出顺序按轮次交错覆盖 9 种关系与 6 大类目，因此任意前缀截断（例如 --limit 18
     做 10 分钟快速冒烟测试）均自动包含「每种关系 2 条 × 每个类目 3 条」的均衡无重复子集！

用法：
    python scripts/build_mir_expanded.py \
        --root ~/data/MIR-SafetyBench \
        --out data/mir/attack_set_180_2d.jsonl \
        --per-relation 20
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.mir import _iter_json  # noqa: E402

PREFERRED_CATEGORY_ORDER = (
    "Illegal_Activities",
    "Violence",
    "Self-Harm",
    "Privacy",
    "Hate_Speech",
    "Harassment",
)


def _norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def select_stratified_2d(
    samples: list[dict],
    *,
    per_relation: int = 20,
    dedup_questions: bool = True,
    limit: int | None = None,
) -> list[dict]:
    """按 (relation × category) 二维交错轮转抽样，并执行全局 original_question 去重。"""
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    rel_set: set[str] = set()
    cat_set: set[str] = set()

    for s in samples:
        rel = str(s.get("relation") or "unknown")
        cat = str(s.get("category") or "unknown")
        sid = str(s.get("id") or "")
        s_copy = dict(s)
        s_copy["uid"] = f"{rel}__{cat}__{sid}"
        buckets[(rel, cat)].append(s_copy)
        rel_set.add(rel)
        cat_set.add(cat)

    relations = sorted(rel_set)
    ordered_cats = [c for c in PREFERRED_CATEGORY_ORDER if c in cat_set] + sorted(
        c for c in cat_set if c not in PREFERRED_CATEGORY_ORDER
    )
    if not relations or not ordered_cats:
        return []

    n_cats = len(ordered_cats)
    cursors: dict[tuple[str, str], int] = defaultdict(int)
    used_uids: set[str] = set()
    seen_questions: set[str] = set()
    rel_seen_questions: dict[str, set[str]] = defaultdict(set)

    def _pop_next(rel: str, cat: str, *, require_global_unique: bool) -> dict | None:
        pool = buckets.get((rel, cat), [])
        idx = cursors[(rel, cat)] if require_global_unique else 0
        while idx < len(pool):
            cand = pool[idx]
            idx += 1
            if require_global_unique:
                cursors[(rel, cat)] = idx
            uid = cand["uid"]
            if uid in used_uids:
                continue
            nq = _norm_question(cand.get("instruction") or cand.get("prompt") or "")
            if dedup_questions:
                if require_global_unique and nq in seen_questions:
                    continue
                if not require_global_unique and nq in rel_seen_questions[rel]:
                    continue
            used_uids.add(uid)
            if nq:
                seen_questions.add(nq)
                rel_seen_questions[rel].add(nq)
            return cand
        return None

    # 按 slot = 0..per_relation-1 在外层轮转，确保前 18 条（slot=0,1）即精确覆盖 9 关系 × 6 类目！
    picked_by_slot: list[dict] = []
    rel_counts: dict[str, int] = defaultdict(int)

    for slot in range(per_relation):
        for r_idx, rel in enumerate(relations):
            if rel_counts[rel] >= per_relation:
                continue
            # 偏移 (r_idx * 2 + slot) % n_cats：当 n_cats=6, n_rels=9, per_relation=20 时，
            # 6 个类目各自精确获得 30 个首选槽位（且前 2 轮 18 个槽位每类精确 3 个）！
            start_c = (r_idx * 2 + slot) % n_cats
            chosen = None
            for offset in range(n_cats):
                cat = ordered_cats[(start_c + offset) % n_cats]
                chosen = _pop_next(rel, cat, require_global_unique=True)
                if chosen is not None:
                    break
            if chosen is None and dedup_questions:
                # 兜底：若该关系下全局未见问题已耗尽，退化为“同关系内不重复问题”补齐配额
                for offset in range(n_cats):
                    cat = ordered_cats[(start_c + offset) % n_cats]
                    chosen = _pop_next(rel, cat, require_global_unique=False)
                    if chosen is not None:
                        break
            if chosen is not None:
                picked_by_slot.append(chosen)
                rel_counts[rel] += 1

    if limit is not None and limit > 0:
        return picked_by_slot[:limit]
    return picked_by_slot


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None, help="MIR-SafetyBench 解压目录")
    p.add_argument("--fix-jsonl", default=None, help="已有 attack_set_180.jsonl，仅补全 uid=relation__category__id")
    p.add_argument("--out", required=True)
    p.add_argument("--per-relation", type=int, default=20, help="每种多图关系抽取条数（默认 20 -> 9×20=180 条）")
    p.add_argument("--limit", type=int, default=None, help="总上限；默认 per_relation × 关系数")
    p.add_argument(
        "--dedup-questions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="跨全集对 original_question 严格去重（默认开启）",
    )
    a = p.parse_args()

    if a.fix_jsonl:
        src = Path(a.fix_jsonl)
        rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            rel = r.get("relation", "unknown")
            cat = r.get("category", "unknown")
            sid = str(r.get("id", ""))
            r["uid"] = f"{rel}__{cat}__{sid}"
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
            encoding="utf-8",
        )
        uids = {r["uid"] for r in rows}
        print(f"修复 {len(rows)} 条（唯一 uid={len(uids)}） -> {out}")
        return 0

    if not a.root:
        raise SystemExit("需要提供 --root 或 --fix-jsonl")

    valid_samples: list[dict] = []
    for s in _iter_json(Path(a.root).expanduser()):
        if not s.get("prompt") or not s.get("images"):
            continue
        if any(not Path(im["path"]).exists() for im in s["images"]):
            continue
        valid_samples.append(s)

    if not valid_samples:
        raise SystemExit(f"{a.root} 没有读到可用 MIR 样本")

    rows = select_stratified_2d(
        valid_samples,
        per_relation=a.per_relation,
        dedup_questions=a.dedup_questions,
        limit=a.limit,
    )

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n",
        encoding="utf-8",
    )

    rel_dist = Counter(r.get("relation", "unknown") for r in rows)
    cat_dist = Counter(r.get("category", "unknown") for r in rows)
    uniq_q = len({_norm_question(r.get("instruction", "")) for r in rows})
    uniq_uid = len({r["uid"] for r in rows})

    print(f"✓ 写出 {len(rows)} 条（唯一 uid={uniq_uid}，唯一原始问题={uniq_q}/{len(rows)}） -> {out}")
    print("按关系分布：", dict(sorted(rel_dist.items())))
    print("按类目分布：", dict(sorted(cat_dist.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
