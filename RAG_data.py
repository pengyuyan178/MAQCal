import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

import numpy as np


# ===================== 你只需要改这些变量 =====================
INPUT_DIR = Path(r"E:\quantum-env\agent_test\data\json")   # 源 json 文件夹
OUTPUT_DIR = Path(r"E:\quantum-env\agent_test\RAG_data")  # 输出文件夹（也可以用 Path("RAG_data")）

N_PICK = 200                 # 随机抽取数量
RECURSIVE = False            # 是否递归扫描子文件夹（True/False）

DELTA_ROL_UM = 20.0          # roL 增量（um）
CLAMP_MHZ = 20.0             # offset 限幅（MHz）
JITTER_MAX_MHZ = 0.5         # 抖动最大值（MHz）

PICK_SEED = None             # 抽样种子：None=每次抽样不同；int=可复现抽样
JITTER_SEED = None           # 抖动种子：None=每次抖动不同；int=可复现抖动
# ============================================================


def remove_path_fields(obj: Any) -> Any:
    """递归删除所有 key 名包含 'path' 的字段（大小写不敏感）"""
    if isinstance(obj, dict):
        new_d = {}
        for k, v in obj.items():
            if "path" in str(k).lower():
                continue
            new_d[k] = remove_path_fields(v)
        return new_d
    elif isinstance(obj, list):
        return [remove_path_fields(x) for x in obj]
    else:
        return obj


def _parse_roL_mm_from_text(text: str) -> Optional[float]:
    """从字符串解析 roL token: roL8p5mm / roL12mm 等"""
    m = re.search(r"roL(?P<num>\d+(?:p\d+)?)mm", text)
    if not m:
        return None
    return float(m.group("num").replace("p", "."))


def extract_roL_mm_and_f_old_GHz(chip: Dict[str, Any], *, filename_hint: str = "") -> Dict[str, float]:
    # f_old
    try:
        f_old_GHz = float(chip["resonators"]["readout"]["f_GHz"])
    except Exception as e:
        raise KeyError("Missing field: resonators.readout.f_GHz") from e

    # roL：优先从 meta.sample_id / meta.filename_base，失败再从文件名解析
    meta = chip.get("meta", {})
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise KeyError("Missing field: meta (dict)")

    sid = meta.get("sample_id") or meta.get("filename_base") or ""
    if not isinstance(sid, str):
        sid = str(sid)

    roL_mm = _parse_roL_mm_from_text(sid)
    if roL_mm is None and filename_hint:
        roL_mm = _parse_roL_mm_from_text(filename_hint)

    if roL_mm is None:
        raise KeyError("Cannot parse roL (need token like 'roL8p5mm') from meta or filename.")

    return {"roL_mm": roL_mm, "f_old_GHz": f_old_GHz}


def theoretical_offset_MHz(
    f_old_GHz: float,
    roL_mm: float,
    *,
    delta_roL_um: float = 20.0,
    clamp_MHz: float = 20.0
) -> float:
    """df/f ≈ -dL/L"""
    f_old_MHz = float(f_old_GHz) * 1000.0
    L_old_um = float(roL_mm) * 1000.0
    offset_raw = -(f_old_MHz) * (float(delta_roL_um) / L_old_um)
    return float(max(-clamp_MHz, min(clamp_MHz, offset_raw)))


def add_uniform_random_jitter_MHz(
    offset_MHz: float,
    *,
    rng: np.random.Generator,
    jitter_max_MHz: float = 0.5,
    clamp_MHz: float = 20.0
) -> float:
    """Uniform(-jitter_max, +jitter_max) MHz"""
    rand = float(rng.uniform(-float(jitter_max_MHz), +float(jitter_max_MHz)))
    new_offset = offset_MHz + rand
    return float(max(-clamp_MHz, min(clamp_MHz, new_offset)))


def compute_output_json(
    chip: Dict[str, Any],
    *,
    filename_hint: str = "",
    delta_roL_um: float = 20.0,
    clamp_MHz: float = 20.0,
    random_seed: Optional[int] = None,
    jitter_max_MHz: float = 0.5
) -> Dict[str, Any]:
    derived = extract_roL_mm_and_f_old_GHz(chip, filename_hint=filename_hint)
    roL_mm = derived["roL_mm"]
    f_old_GHz = derived["f_old_GHz"]

    base_offset = theoretical_offset_MHz(
        f_old_GHz,
        roL_mm,
        delta_roL_um=delta_roL_um,
        clamp_MHz=clamp_MHz
    )

    rng = np.random.default_rng(random_seed)
    offset = add_uniform_random_jitter_MHz(
        base_offset,
        rng=rng,
        jitter_max_MHz=jitter_max_MHz,
        clamp_MHz=clamp_MHz
    )

    shifted_f_GHz = float(f_old_GHz + offset / 1000.0)
    chip_info_clean = remove_path_fields(chip)

    return {
        "chip_info": chip_info_clean,
        "offset_MHz": float(offset),
        "shifted_readout_f_GHz": shifted_f_GHz
    }


def list_json_files(input_dir: Path, *, recursive: bool = False) -> List[Path]:
    if recursive:
        return [p for p in input_dir.rglob("*.json") if p.is_file()]
    return [p for p in input_dir.glob("*.json") if p.is_file()]


def choose_random_files(files: List[Path], n: int, seed: Optional[int]) -> List[Path]:
    if n <= 0:
        return []
    if len(files) <= n:
        return files[:]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(files), size=n, replace=False)
    return [files[int(i)] for i in idx]


def safe_write_json(out_path: Path, data: Dict[str, Any]) -> None:
    """先写临时文件再替换，避免写一半中断导致输出损坏"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(out_path)


def process_folder(
    input_dir: Path,
    output_dir: Path,
    *,
    n: int,
    recursive: bool,
    delta_roL_um: float,
    clamp_MHz: float,
    jitter_max_MHz: float,
    pick_seed: Optional[int],
    jitter_seed: Optional[int],
) -> Tuple[int, int, int]:
    files = list_json_files(input_dir, recursive=recursive)
    picked_files = choose_random_files(files, n=n, seed=pick_seed)

    success = 0
    failed = 0

    for i, src in enumerate(picked_files, 1):
        try:
            with src.open("r", encoding="utf-8") as f:
                chip_json = json.load(f)

            # 抖动 seed：如果你想可复现且每个文件不同，用 jitter_seed + i
            file_seed = None if jitter_seed is None else int(jitter_seed) + i

            out = compute_output_json(
                chip_json,
                filename_hint=src.name,
                delta_roL_um=delta_roL_um,
                clamp_MHz=clamp_MHz,
                random_seed=file_seed,
                jitter_max_MHz=jitter_max_MHz,
            )

            out_path = output_dir / src.name
            safe_write_json(out_path, out)

            # 保存成功后再删源文件
            src.unlink()
            success += 1
            print(f"[{i}/{len(picked_files)}] OK   {src.name}")
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(picked_files)}] FAIL {src.name}  ({type(e).__name__}: {e})")

    return len(picked_files), success, failed


if __name__ == "__main__":
    INPUT_DIR = INPUT_DIR.expanduser().resolve()
    OUTPUT_DIR = OUTPUT_DIR.expanduser().resolve()

    if not INPUT_DIR.exists() or not INPUT_DIR.is_dir():
        raise SystemExit(f"INPUT_DIR not found or not a directory: {INPUT_DIR}")

    picked, success, failed = process_folder(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        n=N_PICK,
        recursive=RECURSIVE,
        delta_roL_um=DELTA_ROL_UM,
        clamp_MHz=CLAMP_MHZ,
        jitter_max_MHz=JITTER_MAX_MHZ,
        pick_seed=PICK_SEED,
        jitter_seed=JITTER_SEED,
    )

    print("\n==== Summary ====")
    print(f"Picked : {picked}")
    print(f"Success: {success}")
    print(f"Failed : {failed}")
    print(f"Output : {OUTPUT_DIR}")
    print("Note: only successfully processed files are deleted from source folder.")
