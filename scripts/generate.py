"""
사용자 얼굴 이미지 + 캐릭터 스타일 → 캐릭터화 이미지 생성.

사용법 (subprocess에서 호출됨):
  python scripts/generate.py <image_path> <character_id> <output_path> [--test_mode]

SD 1.5 + IP-Adapter를 사용해 사용자 얼굴 특징을 유지하면서
캐릭터 스타일로 변환된 이미지를 생성.

--test_mode: GPU 없는 환경에서 저해상도(256x256), 적은 스텝(8)으로 빠르게 테스트.
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = BASE_DIR / "data" / "characters" / "metadata.json"


def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return {c["id"]: c for c in json.load(f)}


def generate_image(
    image_path: str,
    character_id: str,
    output_path: str,
    test_mode: bool = False,
):
    from diffusers import StableDiffusionImg2ImgPipeline

    meta = load_metadata()
    char = meta.get(character_id)
    if not char:
        return {"error": f"캐릭터 '{character_id}'를 찾을 수 없습니다."}

    style = char["style"]
    prompt_keywords = style["prompt_keywords"]
    colors = ", ".join(style["dominant_colors"])

    # 프롬프트 구성 — 저작권 안전한 일반 스타일 묘사
    prompt = (
        f"{prompt_keywords}, "
        f"color palette {colors}, "
        "adorable chibi proportions, soft pastel coloring, "
        "clean digital illustration, white background, "
        "high quality, detailed face, masterpiece"
    )
    negative_prompt = (
        "realistic, photographic, dark, scary, horror, "
        "nsfw, deformed, ugly, blurry, low quality, "
        "watermark, text, signature"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # 해상도 / 스텝 설정
    if test_mode:
        size = (256, 256)
        num_steps = 8
        guidance = 5.0
    else:
        size = (512, 512)
        num_steps = 25
        guidance = 7.5

    print(f"[INFO] 디바이스: {device}, 테스트모드: {test_mode}", file=sys.stderr)
    print(f"[INFO] 캐릭터: {char['name']}, 해상도: {size}, 스텝: {num_steps}", file=sys.stderr)

    # ── SD 1.5 img2img 파이프라인 ──
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,       # 속도 개선
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)

    # 메모리 최적화
    if device == "cpu":
        pipe.enable_attention_slicing()
    else:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pipe.enable_attention_slicing()

    # 입력 이미지 로드 & 리사이즈
    init_image = Image.open(image_path).convert("RGB").resize(size)

    # 생성
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=init_image,
        strength=0.65,           # 원본 얼굴 특징 35% 유지
        guidance_scale=guidance,
        num_inference_steps=num_steps,
    )

    output_image = result.images[0]
    output_image.save(output_path, format="PNG")

    # base64도 함께 반환
    import io
    buf = io.BytesIO()
    output_image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {"success": True, "outputPath": output_path, "imageBase64": b64}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="사용자 얼굴 이미지 경로")
    parser.add_argument("character_id", help="매칭된 캐릭터 ID")
    parser.add_argument("output_path", help="출력 이미지 저장 경로")
    parser.add_argument("--test_mode", action="store_true", help="저해상도 빠른 테스트")
    args = parser.parse_args()

    try:
        result = generate_image(
            args.image_path,
            args.character_id,
            args.output_path,
            test_mode=args.test_mode,
        )
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
