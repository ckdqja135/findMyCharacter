"""
입력 이미지 → CLIP 임베딩 → 캐릭터 embeddings.npy와 코사인 유사도 → Top-K 반환.

사용법 (subprocess에서 호출됨):
  python scripts/match.py <image_path> [--top_k 3]

출력: JSON stdout
  {
    "best": {"id": "heartsping", "name": "하츄핑", "score": 0.87},
    "topK": [...]
  }
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    import open_clip
except ImportError:
    print(json.dumps({"error": "open-clip-torch not installed"}))
    sys.exit(1)

BASE_DIR = Path(__file__).resolve().parent.parent
CHARACTERS_DIR = BASE_DIR / "data" / "characters"
METADATA_PATH = CHARACTERS_DIR / "metadata.json"
EMBEDDINGS_PATH = CHARACTERS_DIR / "embeddings.npy"
IDS_PATH = CHARACTERS_DIR / "embedding_ids.json"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (D,), b: (N, D) → (N,)"""
    return b @ a  # 이미 정규화된 벡터이므로 내적 = 코사인 유사도


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="분석할 이미지 경로")
    parser.add_argument("--top_k", type=int, default=3, help="상위 K개 반환")
    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        print(json.dumps({"error": f"이미지 파일 없음: {image_path}"}))
        sys.exit(1)

    # 임베딩/메타데이터 로드
    if not EMBEDDINGS_PATH.exists():
        print(json.dumps({"error": "embeddings.npy 없음. build_embeddings.py를 먼저 실행하세요."}))
        sys.exit(1)

    char_embeddings = np.load(EMBEDDINGS_PATH)  # (N, 512)
    with open(IDS_PATH, "r", encoding="utf-8") as f:
        char_ids = json.load(f)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    id_to_meta = {c["id"]: c for c in metadata}

    # 모델 로드 + 이미지 임베딩
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device
    )
    model.eval()

    img = Image.open(image_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        user_emb = model.encode_image(tensor)
    user_emb = user_emb / user_emb.norm(dim=-1, keepdim=True)
    user_emb = user_emb.cpu().numpy().flatten()

    # 유사도 계산
    scores = cosine_similarity(user_emb, char_embeddings)
    top_indices = np.argsort(scores)[::-1][: args.top_k]

    results = []
    for idx in top_indices:
        cid = char_ids[idx]
        meta = id_to_meta.get(cid, {})
        results.append({
            "id": cid,
            "name": meta.get("name", cid),
            "score": round(float(scores[idx]), 4),
            "thumbnail": meta.get("thumbnail", ""),
            "description": meta.get("description", ""),
        })

    output = {
        "best": results[0] if results else None,
        "topK": results,
    }
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
