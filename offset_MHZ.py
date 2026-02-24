import json
import re
from typing import Any, Dict, Optional

import numpy as np


def remove_path_fields(obj: Any) -> Any:
    """
    递归删除所有 key 名包含 'path' 的字段（大小写不敏感），例如：
      - gds_path
      - xxxPath
      - path
    """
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


def extract_roL_mm_and_f_old_GHz(chip: Dict[str, Any]) -> Dict[str, float]:
    # f_old
    try:
        f_old_GHz = float(chip["resonators"]["readout"]["f_GHz"])
    except Exception as e:
        raise KeyError("Missing field: resonators.readout.f_GHz") from e

    # roL from meta.sample_id / meta.filename_base
    meta = chip.get("meta", {})
    if not isinstance(meta, dict):
        raise KeyError("Missing field: meta (dict)")

    sid = meta.get("sample_id") or meta.get("filename_base") or ""
    if not isinstance(sid, str):
        sid = str(sid)

    m = re.search(r"roL(?P<num>\d+(?:p\d+)?)mm", sid)
    if not m:
        raise KeyError("Cannot parse roL from meta.sample_id/meta.filename_base (need token like 'roL8p5mm').")

    roL_mm = float(m.group("num").replace("p", "."))
    return {"roL_mm": roL_mm, "f_old_GHz": f_old_GHz}


def theoretical_offset_MHz(
    f_old_GHz: float,
    roL_mm: float,
    *,
    delta_roL_um: float = 20.0,
    clamp_MHz: float = 20.0
) -> float:
    """
    理论偏移（MHz）：df/f ≈ -dL/L
    df_MHz = -f_old_MHz * (dL/L)
    """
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
    """
    随机抖动：rand ~ Uniform(-0.5, +0.5) MHz
    """
    rand = float(rng.uniform(-float(jitter_max_MHz), +float(jitter_max_MHz)))
    new_offset = offset_MHz + rand
    return float(max(-clamp_MHz, min(clamp_MHz, new_offset)))


def compute_output_json(
    chip: Dict[str, Any],
    *,
    delta_roL_um: float = 20.0,
    clamp_MHz: float = 20.0,
    random_seed: Optional[int] = None,
    jitter_max_MHz: float = 0.5
) -> Dict[str, Any]:
    # 1) 计算 offset 需要的 roL 与 f_old
    derived = extract_roL_mm_and_f_old_GHz(chip)
    roL_mm = derived["roL_mm"]
    f_old_GHz = derived["f_old_GHz"]

    # 2) 理论 offset
    base_offset = theoretical_offset_MHz(
        f_old_GHz,
        roL_mm,
        delta_roL_um=delta_roL_um,
        clamp_MHz=clamp_MHz
    )

    # 3) 加随机抖动（-0.5~+0.5 MHz）
    rng = np.random.default_rng(random_seed)
    offset = add_uniform_random_jitter_MHz(
        base_offset,
        rng=rng,
        jitter_max_MHz=jitter_max_MHz,
        clamp_MHz=clamp_MHz
    )

    # 4) 偏移后的频率
    shifted_f_GHz = float(f_old_GHz + offset / 1000.0)

    # 5) chip_info = 完整 JSON（去除所有 path 字段）
    chip_info_clean = remove_path_fields(chip)

    return {
        "chip_info": chip_info_clean,
        "offset_MHz": float(offset),
        "shifted_readout_f_GHz": shifted_f_GHz
    }


if __name__ == "__main__":
    path = r"E:\quantum-env\agent_test\data\json\chip_s1_nq1_a0_dx0p000_dy0p000__Lj12p0nH_Cj0p0fF__roL8p5mm__tee_fl120um_fc10_cg3p5um__rpg12p0um.json"

    with open(path, "r", encoding="utf-8") as f:
        chip_json = json.load(f)

    out = compute_output_json(
        chip_json,
        delta_roL_um=20.0,
        clamp_MHz=20.0,
        random_seed=None,  # 想每次不一样就设 None
        jitter_max_MHz=0.5
    )

    print(json.dumps(out, ensure_ascii=False, indent=2))
