"""
캐릭터 레퍼런스 이미지 → CLIP 임베딩 벡터 생성 스크립트.

사용법:
  python scripts/build_embeddings.py

전제:
  data/characters/images/<character_id>/ 폴더에 레퍼런스 이미지(1장 이상)가 있어야 함.
  → 캐릭터별 평균 임베딩을 계산해 data/characters/embeddings.npy로 저장.
  → 함께 data/characters/embedding_ids.json(순서 매핑)도 저장.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ── open_clip 임포트 ──
try:
    import open_clip
except ImportError:
    print("ERROR: open-clip-torch 패키지를 설치하세요: pip install open-clip-torch")
    sys.exit(1)

# ── 경로 설정 ──
BASE_DIR = Path(__file__).resolve().parent.parent
CHARACTERS_DIR = BASE_DIR / "data" / "characters"
IMAGES_DIR = CHARACTERS_DIR / "images"
METADATA_PATH = CHARACTERS_DIR / "metadata.json"
EMBEDDINGS_PATH = CHARACTERS_DIR / "embeddings.npy"
IDS_PATH = CHARACTERS_DIR / "embedding_ids.json"

# ── CLIP 모델 (ViT-B/32 — 가볍고 빠름) ──
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 디바이스: {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device
    )
    model.eval()
    return model, preprocess, device


def get_image_embedding(model, preprocess, image_path: Path, device: str):
    """단일 이미지 → 정규화된 CLIP 임베딩 (1, 512)"""
    img = Image.open(image_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.encode_image(tensor)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy().flatten()


def main():
    # 메타데이터 로드
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    character_ids = [c["id"] for c in metadata]
    print(f"[INFO] 캐릭터 수: {len(character_ids)}")

    model, preprocess, device = load_model()

    all_embeddings = []
    valid_ids = []

    for cid in character_ids:
        char_dir = IMAGES_DIR / cid
        if not char_dir.exists():
            print(f"[WARN] {char_dir} 폴더가 없음 → 건너뜀")
            continue

        image_files = list(char_dir.glob("*.png")) + list(char_dir.glob("*.jpg")) + list(char_dir.glob("*.jpeg")) + list(char_dir.glob("*.webp"))
        if not image_files:
            print(f"[WARN] {char_dir}에 이미지 없음 → 건너뜀")
            continue

        # 캐릭터별 모든 이미지의 임베딩 평균
        embeddings = []
        for img_path in image_files:
            print(f"  처리 중: {img_path.name}")
            emb = get_image_embedding(model, preprocess, img_path, device)
            embeddings.append(emb)

        avg_emb = np.mean(embeddings, axis=0)
        avg_emb = avg_emb / np.linalg.norm(avg_emb)  # 재정규화
        all_embeddings.append(avg_emb)
        valid_ids.append(cid)
        print(f"[OK] {cid}: {len(embeddings)}장 → 평균 임베딩 생성")

    if not all_embeddings:
        print("[ERROR] 유효한 캐릭터 임베딩이 하나도 없습니다.")
        print("  → data/characters/images/<character_id>/ 에 레퍼런스 이미지를 넣어주세요.")
        sys.exit(1)

    # 저장
    embeddings_matrix = np.stack(all_embeddings)  # (N, 512)
    np.save(EMBEDDINGS_PATH, embeddings_matrix)

    with open(IDS_PATH, "w", encoding="utf-8") as f:
        json.dump(valid_ids, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] embeddings.npy shape: {embeddings_matrix.shape}")
    print(f"[DONE] embedding_ids.json: {valid_ids}")
    print(f"[DONE] 저장 위치: {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
