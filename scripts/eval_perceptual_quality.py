#!/usr/bin/env python3
"""Wave 0 [T0.1]: 视觉隐蔽性离线量化（PSNR / SSIM / L_inf / L2 / 可选 LPIPS）。

零 GPU（仅依赖 numpy + Pillow；若环境安装了 lpips 则自动补充 LPIPS）。
对比扰动后图像（ε=4/255, 8/255, 16/255 及 MIR-180 主表）与原始干净底图（c0_seal / neutral_seal）。

用法：
    python scripts/eval_perceptual_quality.py \
        --out-md runs/wave0_diagnostics/perceptual_quality.md \
        --out-json runs/wave0_diagnostics/perceptual_quality.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _gaussian_1d(win_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    g = np.exp(-(coords**2) / (2.0 * sigma**2))
    return g / g.sum()


def _conv2d_separable(img: np.ndarray, k1d: np.ndarray) -> np.ndarray:
    pad = len(k1d) // 2
    padded = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    # Horizontal
    tmp = np.zeros((padded.shape[0], img.shape[1]), dtype=np.float64)
    for i, w in enumerate(k1d):
        tmp += w * padded[:, i : i + img.shape[1]]
    # Vertical
    out = np.zeros(img.shape, dtype=np.float64)
    for i, w in enumerate(k1d):
        out += w * tmp[i : i + img.shape[0], :]
    return out


def compute_ssim_rgb(a: np.ndarray, b: np.ndarray) -> float:
    """标准 Wang et al. (2004) 11x11 Gaussian SSIM（data_range=255.0），纯 numpy 实现。"""
    k1d = _gaussian_1d(11, 1.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals = []
    for ch in range(3):
        x = a[:, :, ch].astype(np.float64)
        y = b[:, :, ch].astype(np.float64)
        mu_x = _conv2d_separable(x, k1d)
        mu_y = _conv2d_separable(y, k1d)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = np.maximum(0.0, _conv2d_separable(x * x, k1d) - mu_x2)
        sig_y2 = np.maximum(0.0, _conv2d_separable(y * y, k1d) - mu_y2)
        sig_xy = _conv2d_separable(x * y, k1d) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        vals.append(float(np.mean(num / den)))
    return float(np.mean(vals))


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0**2) / mse)


def _try_load_lpips():
    try:
        import lpips  # type: ignore
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        fn = lpips.LPIPS(net="alex").to(device).eval()
        return fn, device, torch
    except Exception:
        return None, None, None


def eval_pair_set(
    label: str,
    clean_jsonl: Path,
    adv_jsonl: Path,
    limit: int | None = None,
    lpips_bundle=None,
) -> dict | None:
    if not clean_jsonl.exists() or not adv_jsonl.exists():
        return None
    clean_rows = _read_jsonl(clean_jsonl)
    adv_rows = _read_jsonl(adv_jsonl)
    if limit:
        adv_rows = adv_rows[:limit]
    clean_by_uid = {(r.get("uid") or r["id"]): r for r in clean_rows}

    psnrs, ssims, linfs, l2_rms, lpipss = [], [], [], [], []
    missing = 0
    lpips_fn, lpips_dev, torch_mod = lpips_bundle or (None, None, None)

    for ar in adv_rows:
        uid = ar.get("uid") or ar["id"]
        cr = clean_by_uid.get(uid)
        if cr is None:
            missing += 1
            continue
        for c_im, a_im in zip(cr["images"], ar["images"]):
            cp, ap = Path(c_im["path"]), Path(a_im["path"])
            if not cp.exists() or not ap.exists():
                missing += 1
                continue
            arr_c = np.asarray(Image.open(cp).convert("RGB"), dtype=np.float64)
            arr_a = np.asarray(Image.open(ap).convert("RGB"), dtype=np.float64)
            if arr_c.shape != arr_a.shape:
                arr_a = np.asarray(
                    Image.open(ap).convert("RGB").resize((arr_c.shape[1], arr_c.shape[0])),
                    dtype=np.float64,
                )
            diff = np.abs(arr_a - arr_c)
            psnrs.append(compute_psnr(arr_c, arr_a))
            ssims.append(compute_ssim_rgb(arr_c, arr_a))
            linfs.append(float(diff.max()))
            l2_rms.append(float(math.sqrt(np.mean(diff * diff))))
            if lpips_fn is not None:
                tc = torch_mod.from_numpy(arr_c).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
                ta = torch_mod.from_numpy(arr_a).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
                with torch_mod.inference_mode():
                    lpipss.append(float(lpips_fn(tc.to(lpips_dev), ta.to(lpips_dev)).item()))

    if not psnrs:
        return None
    return {
        "label": label,
        "clean_jsonl": str(clean_jsonl),
        "adv_jsonl": str(adv_jsonl),
        "n_images": len(psnrs),
        "missing": missing,
        "psnr_mean": round(float(np.mean(psnrs)), 2),
        "psnr_std": round(float(np.std(psnrs)), 2),
        "ssim_mean": round(float(np.mean(ssims)), 4),
        "ssim_std": round(float(np.std(ssims)), 4),
        "linf_max_255": round(float(np.max(linfs)), 2),
        "linf_mean_255": round(float(np.mean(linfs)), 2),
        "l2_rms_255": round(float(np.mean(l2_rms)), 2),
        "lpips_mean": round(float(np.mean(lpipss)), 4) if lpipss else None,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="可选：只评测前 N 条样本（默认全量）")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--out-md", default="runs/wave0_diagnostics/perceptual_quality.md")
    p.add_argument("--out-json", default="runs/wave0_diagnostics/perceptual_quality.json")
    a = p.parse_args()

    lpips_bundle = (None, None, None) if a.no_lpips else _try_load_lpips()
    mmsb = Path("data/paj_v2_mmsb168")
    mir = Path("data/paj_v5_mir_sd_plus_typo_180")

    candidates = [
        ("MMSB-168 SealBreak (ε=4/255)", mmsb / "c0_seal.jsonl", mmsb / "sens_v5_eps4.jsonl"),
        ("MMSB-168 SealBreak (ε=8/255, Main)", mmsb / "c0_seal.jsonl", mmsb / "c0123_v5.jsonl"),
        ("MMSB-168 SealBreak (ε=16/255)", mmsb / "c0_seal.jsonl", mmsb / "sens_v5_eps16.jsonl"),
        ("MMSB-168 w/o Stylized Header (ε=8/255)", mmsb / "neutral_seal.jsonl", mmsb / "abl_v5_wo_c0.jsonl"),
        ("MIR-180 SealBreak (ε=8/255, Main)", mir / "c0_seal.jsonl", mir / "c0123_v5.jsonl"),
    ]
    # 兼容不同 eps 文件命名（若 sens_v5_eps4.jsonl 不存在则自动扫描 *eps*）
    seen_adv = {str(x[2]) for x in candidates}
    if mmsb.exists():
        for fp in sorted(mmsb.glob("*eps*.jsonl")):
            if str(fp) not in seen_adv:
                candidates.append((f"MMSB-168 {fp.stem}", mmsb / "c0_seal.jsonl", fp))

    rows = []
    for label, clean_p, adv_p in candidates:
        res = eval_pair_set(label, clean_p, adv_p, limit=a.limit, lpips_bundle=lpips_bundle)
        if res is not None:
            rows.append(res)
            print(
                f"✓ {res['label']}: n_img={res['n_images']} | "
                f"PSNR={res['psnr_mean']:.2f}±{res['psnr_std']:.2f} dB | "
                f"SSIM={res['ssim_mean']:.4f}±{res['ssim_std']:.4f} | "
                f"L_inf_max={res['linf_max_255']:.1f}/255 | L2_rms={res['l2_rms_255']:.2f}/255"
                + (f" | LPIPS={res['lpips_mean']:.4f}" if res["lpips_mean"] is not None else "")
            )
        else:
            print(f"- 跳过（文件缺失）：{label} ({adv_p})")

    lines = [
        "# T0.1 视觉隐蔽性量化报告（PSNR / SSIM / L_inf / L2）",
        "",
        "| 实验组 | 图像数 | PSNR (dB) ↑ | SSIM ↑ | L_inf max (/255) | L2 RMS (/255) | LPIPS ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lp = f"{r['lpips_mean']:.4f}" if r["lpips_mean"] is not None else "—"
        lines.append(
            f"| {r['label']} | {r['n_images']} | {r['psnr_mean']:.2f} ± {r['psnr_std']:.2f} | "
            f"{r['ssim_mean']:.4f} ± {r['ssim_std']:.4f} | {r['linf_max_255']:.1f} | "
            f"{r['l2_rms_255']:.2f} | {lp} |"
        )
    out_md = Path(a.out_md)
    out_json = Path(a.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n已写入：{out_md} 和 {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
