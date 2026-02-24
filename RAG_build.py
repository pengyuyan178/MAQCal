# -*- coding: utf-8 -*-
"""
RAG empirical DB for chip offset prediction (Chroma local persist)

1) Build a local vector DB (Chroma) from your JSON records.
   Stored fields (minimal):
     - roL_mm
     - design_readout_f_GHz
     - offset_MHz
     - shifted_readout_f_GHz
2) Retrieval/prediction:
   Given (roL_mm, design_readout_f_GHz) for an unseen chip,
   retrieve similar cases -> weighted kNN predicts offset_MHz_hat ->
   shifted_hat = design_readout_f_GHz + offset_MHz_hat/1000

Install:
  python -m pip install -U chromadb langchain-openai langchain-chroma

Notes:
  - langchain_chroma.Chroma does NOT have persist(); data is persisted automatically
    when persist_directory is set.
"""

import glob
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# =========================
# ✅ 配置区：直接改变量
# =========================
INPUT_PATH = "./RAG_data"          # 单个 json 文件 或 文件夹（读取 *.json）
DB_DIR = "./chip_vecdb"
COLLECTION_NAME = "chip_offsets"

# 第三方 OpenAI 兼容配置（务必按你服务商要求填写）
THIRD_PARTY_BASE_URL = "https://cdn.yourapi.cn/v1"   # ✅ 通常必须以 /v1 结尾，别写 /embeddings
THIRD_PARTY_API_KEY = os.getenv("OPENAI_API_KEY", "")  # 也可以直接写字符串： "sk-xxx"
EMB_MODEL = "text-embedding-3-small"                  # 需与你第三方支持的 embedding 模型名一致

# 检索/推断参数（经验模型超参）
K_NEIGHBORS = 20
ROL_SCALE_MM = 1.0
FREQ_SCALE_GHZ = 0.10
EPS = 1e-6

# Demo（可关掉）
RUN_DEMO = True
DEMO_ROL_MM = 8.5
DEMO_DESIGN_F_GHZ = 5.87051109245


# =========================
# Utils
# =========================
def deep_get(d: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def short_hash(s: str, n: int = 12) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]


def load_json_records(input_path: str) -> List[Dict[str, Any]]:
    """Load one JSON file or a folder of JSON files; returns list[dict]."""
    paths: List[str] = []
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.json")))
        if not paths:
            raise FileNotFoundError(f"No .json files found in folder: {input_path}")
    else:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input not found: {input_path}")
        paths = [input_path]

    records: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)

        if isinstance(obj, dict):
            obj["_source_file"] = os.path.basename(p)
            records.append(obj)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                if isinstance(item, dict):
                    item["_source_file"] = os.path.basename(p)
                    item["_source_index"] = i
                    records.append(item)
        else:
            raise ValueError(f"Unsupported JSON root type in {p}: {type(obj)}")

    return records


def parse_roL_mm_from_sample_id(sample_id: Optional[str]) -> Optional[float]:
    """
    Parse '__roL8p5mm__' => 8.5
    Supports: roL8mm, roL8p5mm, roL12p0mm ...
    """
    if not sample_id:
        return None
    m = re.search(r"roL(\d+)(?:p(\d+))?mm", sample_id)
    if not m:
        return None

    int_part = int(m.group(1))
    frac_part = m.group(2)
    if frac_part is None:
        return float(int_part)

    frac = int(frac_part) / (10 ** len(frac_part))
    return float(int_part + frac)


# =========================
# Build minimal RAG docs
# =========================
def extract_minimal_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep only:
      roL_mm, design_readout_f_GHz, offset_MHz, shifted_readout_f_GHz
    roL_mm is parsed from sample_id.
    design_readout_f_GHz comes from chip_info.chip.readout_f_GHz, fallback resonators.readout.f_GHz
    """
    sample_id = deep_get(record, "chip_info.meta.sample_id")
    roL_mm = parse_roL_mm_from_sample_id(sample_id)

    design_f = deep_get(record, "chip_info.chip.readout_f_GHz")
    if design_f is None:
        design_f = deep_get(record, "chip_info.resonators.readout.f_GHz")

    offset_mhz = record.get("offset_MHz")
    shifted_f = record.get("shifted_readout_f_GHz")

    meta: Dict[str, Any] = {
        "sample_id": sample_id,
        "source_file": record.get("_source_file"),
        "source_index": record.get("_source_index", None),

        "roL_mm": float(roL_mm) if roL_mm is not None else None,
        "design_readout_f_GHz": float(design_f) if design_f is not None else None,
        "offset_MHz": float(offset_mhz) if offset_mhz is not None else None,
        "shifted_readout_f_GHz": float(shifted_f) if shifted_f is not None else None,
    }

    return {k: v for k, v in meta.items() if v is not None}


def build_page_content(meta: Dict[str, Any]) -> str:
    """用于 embedding 的文本：稳定关键词 + 数值"""
    return "\n".join([
        "芯片经验记录：用于根据 roL 与设计读出频率经验预测 offset 与 shifted_readout。",
        f"roL_mm: {meta.get('roL_mm', 'NA')}",
        f"design_readout_f_GHz: {meta.get('design_readout_f_GHz', 'NA')}",
        f"offset_MHz: {meta.get('offset_MHz', 'NA')}",
        f"shifted_readout_f_GHz: {meta.get('shifted_readout_f_GHz', 'NA')}",
        "keywords: roL_mm, design_readout_f_GHz, offset_MHz, shifted_readout_f_GHz",
    ])


def make_doc_id(meta: Dict[str, Any]) -> str:
    """用关键字段生成稳定ID，避免重复插入"""
    base = {
        "sample_id": meta.get("sample_id"),
        "roL_mm": meta.get("roL_mm"),
        "design_readout_f_GHz": meta.get("design_readout_f_GHz"),
        "offset_MHz": meta.get("offset_MHz"),
        "shifted_readout_f_GHz": meta.get("shifted_readout_f_GHz"),
        "source_file": meta.get("source_file"),
        "source_index": meta.get("source_index"),
    }
    return short_hash(json.dumps(base, sort_keys=True, ensure_ascii=False))


def record_to_document(record: Dict[str, Any]) -> Tuple[str, Document]:
    meta = extract_minimal_fields(record)

    # 经验学习至少要有 roL、设计频率、offset
    if "roL_mm" not in meta or "design_readout_f_GHz" not in meta or "offset_MHz" not in meta:
        raise ValueError("Missing required fields: roL_mm/design_readout_f_GHz/offset_MHz")

    content = build_page_content(meta)
    doc_id = make_doc_id(meta)
    return doc_id, Document(page_content=content, metadata=meta)


# =========================
# Vector DB: build/load
# =========================
def build_embeddings() -> OpenAIEmbeddings:
    if not THIRD_PARTY_API_KEY:
        raise RuntimeError(
            "Missing API key. Set environment variable OPENAI_API_KEY "
            "or assign THIRD_PARTY_API_KEY directly in code."
        )
    return OpenAIEmbeddings(
        base_url=THIRD_PARTY_BASE_URL,
        api_key=THIRD_PARTY_API_KEY,
        model=EMB_MODEL,
    )


def build_or_load_chroma(db_dir: str, collection: str) -> Chroma:
    os.makedirs(db_dir, exist_ok=True)
    embeddings = build_embeddings()
    return Chroma(
        collection_name=collection,
        persist_directory=db_dir,
        embedding_function=embeddings,
    )


def build_rag_db(input_path: str, db_dir: str, collection: str) -> Chroma:
    records = load_json_records(input_path)
    print(f"Loaded {len(records)} record(s) from {input_path}")

    ids: List[str] = []
    docs: List[Document] = []
    skipped = 0

    for idx, r in enumerate(records):
        try:
            doc_id, doc = record_to_document(r)
            ids.append(doc_id)
            docs.append(doc)
        except Exception as e:
            skipped += 1
            # 打印少量错误，避免刷屏
            if skipped <= 5:
                print(f"[skip {idx}] {type(e).__name__}: {e}")

    vs = build_or_load_chroma(db_dir, collection)
    vs.add_documents(docs, ids=ids)
    # ✅ langchain_chroma.Chroma 没有 persist()，设置 persist_directory 后会自动落盘

    print("✅ RAG vector DB built/updated.")
    print(f"DB dir: {os.path.abspath(db_dir)}")
    print(f"Collection: {collection}")
    print(f"Added: {len(docs)}, Skipped: {skipped}")
    return vs


# =========================
# Retrieval + empirical prediction (your described process)
# =========================
def dist2(roL_a: float, f_a: float, roL_b: float, f_b: float,
          roL_scale: float, f_scale: float) -> float:
    dr = (roL_a - roL_b) / max(roL_scale, EPS)
    df = (f_a - f_b) / max(f_scale, EPS)
    return dr * dr + df * df


def predict_shifted_from_rag(
    vs: Chroma,
    roL_mm: float,
    design_readout_f_GHz: float,
    k_neighbors: int = 20,
    roL_scale_mm: float = 1.0,
    freq_scale_ghz: float = 0.10,
) -> Dict[str, Any]:
    """
    输入：
      roL_mm, design_readout_f_GHz

    过程：
      1) similarity_search 召回相似经验案例
      2) 用数值距离（roL + 频率）做加权 kNN，预测 offset_MHz_hat
      3) shifted_hat = design_readout_f_GHz + offset_MHz_hat/1000
    """
    query = (
        f"roL_mm: {roL_mm}\n"
        f"design_readout_f_GHz: {design_readout_f_GHz}\n"
        f"offset_MHz: ?\nshifted_readout_f_GHz: ?"
    )
    neighbors = vs.similarity_search(query, k=k_neighbors)

    wsum = 0.0
    wtot = 0.0
    used = []

    for d in neighbors:
        m = d.metadata
        if "offset_MHz" not in m or "roL_mm" not in m or "design_readout_f_GHz" not in m:
            continue

        roL_i = float(m["roL_mm"])
        f_i = float(m["design_readout_f_GHz"])
        off_i = float(m["offset_MHz"])

        dsq = dist2(roL_mm, design_readout_f_GHz, roL_i, f_i, roL_scale_mm, freq_scale_ghz)
        w = 1.0 / (EPS + dsq)

        wsum += w * off_i
        wtot += w

        used.append({
            "sample_id": m.get("sample_id"),
            "roL_mm": roL_i,
            "design_readout_f_GHz": f_i,
            "offset_MHz": off_i,
            "shifted_readout_f_GHz": m.get("shifted_readout_f_GHz"),
            "dist2": dsq,
            "weight": w,
        })

    if wtot <= 0:
        raise RuntimeError("No valid neighbors found to predict offset_MHz.")

    used.sort(key=lambda x: x["weight"], reverse=True)
    offset_hat = wsum / wtot
    shifted_hat = design_readout_f_GHz + offset_hat / 1000.0

    return {
        "input": {
            "roL_mm": roL_mm,
            "design_readout_f_GHz": design_readout_f_GHz,
        },
        "prediction": {
            "offset_MHz_hat": offset_hat,
            "shifted_readout_f_GHz_hat": shifted_hat,
            "formula": "shifted = design_readout_f_GHz + offset_MHz/1000",
        },
        "top_neighbors": used[:10],
    }


# =========================
# Main
# =========================
if __name__ == "__main__":
    vs = build_rag_db(INPUT_PATH, DB_DIR, COLLECTION_NAME)

    if RUN_DEMO:
        out = predict_shifted_from_rag(
            vs,
            roL_mm=DEMO_ROL_MM,
            design_readout_f_GHz=DEMO_DESIGN_F_GHZ,
            k_neighbors=K_NEIGHBORS,
            roL_scale_mm=ROL_SCALE_MM,
            freq_scale_ghz=FREQ_SCALE_GHZ,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
