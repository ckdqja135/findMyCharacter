"""
사용자 얼굴 이미지 + 캐릭터 스타일 → 캐릭터화 이미지 생성.

사용법 (subprocess에서 호출됨):
  python scripts/generate.py <image_path> <character_id> <output_path> [--test_mode]

애니메 특화 모델(Counterfeit-V3.0) + 2-pass 생성:
  1차: 캐릭터 스타일로 전신 생성
  2차: 얼굴 영역만 낮은 strength로 재생성 → 사용자 얼굴 특징 보존
"""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageEnhance

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_PATH = BASE_DIR / "data" / "characters" / "metadata.json"
IMAGES_DIR = BASE_DIR / "data" / "characters" / "images"

# 모델 목록 (순서대로 시도, 실패 시 다음으로 폴백)
MODEL_IDS = [
    "Linaqruf/anything-v3.0",       # 애니메 특화
    "runwayml/stable-diffusion-v1-5", # 범용 폴백
]


def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return {c["id"]: c for c in json.load(f)}


def find_reference_image(character_id: str) -> Path | None:
    char_dir = IMAGES_DIR / character_id
    if not char_dir.exists():
        return None
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        files = list(char_dir.glob(ext))
        if files:
            return files[0]
    return None


def build_gradient_blend(
    user_image: Image.Image,
    ref_image: Image.Image,
    size: tuple[int, int],
) -> Image.Image:
    """그라데이션 블렌딩: 얼굴(위)은 사용자 비중 높고, 몸(아래)은 캐릭터 비중 높게."""
    w, h = size
    ref_resized = ref_image.resize(size, Image.LANCZOS)
    user_resized = user_image.resize(size, Image.LANCZOS)

    gradient = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        if y < h * 0.3:
            gradient[y, :] = 0.7
        elif y < h * 0.6:
            t = (y - h * 0.3) / (h * 0.3)
            gradient[y, :] = 0.7 * (1 - t)
        else:
            gradient[y, :] = 0.0

    user_arr = np.array(user_resized, dtype=np.float32)
    ref_arr = np.array(ref_resized, dtype=np.float32)
    mask = gradient[:, :, np.newaxis]
    blended_arr = user_arr * mask + ref_arr * (1 - mask)
    blended = Image.fromarray(blended_arr.astype(np.uint8))

    blended = ImageEnhance.Color(blended).enhance(1.3)
    blended = ImageEnhance.Brightness(blended).enhance(1.05)

    return blended


def build_face_init(
    generated: Image.Image,
    user_image: Image.Image,
    size: tuple[int, int],
) -> Image.Image:
    """2차 패스용 초기 이미지: 생성된 캐릭터 몸체 + 사용자 얼굴 영역 강하게 합성."""
    w, h = size
    user_resized = user_image.resize(size, Image.LANCZOS)

    # 얼굴 영역: 타원형 그라데이션 마스크
    mask = np.zeros((h, w), dtype=np.float32)
    cy, cx = h * 0.22, w * 0.5
    ry, rx = h * 0.2, w * 0.3

    for y in range(h):
        for x in range(w):
            dist = ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2
            if dist < 1.0:
                mask[y, x] = 0.6 * (1 - dist ** 0.5)

    # 마스크 블러로 경계 부드럽게
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=12))
    mask = np.array(mask_img, dtype=np.float32) / 255.0

    gen_arr = np.array(generated, dtype=np.float32)
    user_arr = np.array(user_resized, dtype=np.float32)
    mask_3d = mask[:, :, np.newaxis]

    result_arr = gen_arr * (1 - mask_3d) + user_arr * mask_3d
    return Image.fromarray(result_arr.astype(np.uint8))


def generate_image(
    image_path: str,
    character_id: str,
    output_path: str,
    test_mode: bool = False,
):
    from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

    meta = load_metadata()
    char = meta.get(character_id)
    if not char:
        return {"error": f"캐릭터 '{character_id}'를 찾을 수 없습니다."}

    style = char["style"]
    prompt_keywords = style["prompt_keywords"]
    colors = ", ".join(style["dominant_colors"])

    # 1차 프롬프트: 전신 캐릭터
    prompt_body = (
        f"{prompt_keywords}, "
        f"color palette {colors}, "
        "full body standing pose, adorable chibi proportions, "
        "big head small body, tiny hands and feet, "
        "soft pastel coloring, clean digital illustration, "
        "simple white background, centered character, "
        "high quality, detailed face, masterpiece, best quality"
    )

    # 2차 프롬프트: 얼굴 디테일 집중
    prompt_face = (
        f"{prompt_keywords}, "
        f"color palette {colors}, "
        "adorable chibi face, big sparkling detailed eyes, "
        "soft pastel coloring, clean digital illustration, "
        "high quality, detailed face, masterpiece, best quality"
    )

    negative_prompt = (
        "realistic, photographic, 3d render, dark, scary, horror, "
        "nsfw, deformed, ugly, blurry, low quality, worst quality, "
        "watermark, text, signature, "
        "cropped, half body, upper body only, portrait, headshot"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if test_mode:
        size = (512, 512)
        steps_body = 15
        steps_face = 10
        guidance = 8.0
        strength_body = 0.75
        strength_face = 0.40
    elif device == "cpu":
        size = (512, 512)
        steps_body = 20
        steps_face = 12
        guidance = 8.0
        strength_body = 0.75
        strength_face = 0.40
    else:
        size = (512, 512)
        steps_body = 25
        steps_face = 15
        guidance = 8.0
        strength_body = 0.70
        strength_face = 0.35

    print(f"[INFO] 디바이스: {device}, 테스트모드: {test_mode}", file=sys.stderr)
    print(f"[INFO] 캐릭터: {char['name']}", file=sys.stderr)
    print(f"[INFO] 1차(전신): {steps_body}스텝 str={strength_body} / 2차(얼굴): {steps_face}스텝 str={strength_face}", file=sys.stderr)

    # 레퍼런스 이미지 확인
    ref_path = find_reference_image(character_id)
    use_ip_adapter = ref_path is not None and device == "cuda"

    # 입력 이미지 로드
    user_image = Image.open(image_path).convert("RGB").resize(size, Image.LANCZOS)

    # 전신 캔버스: 그라데이션 블렌딩
    if ref_path and not use_ip_adapter:
        ref_image = Image.open(ref_path).convert("RGB")
        init_image = build_gradient_blend(user_image, ref_image, size)
        print(f"[INFO] 그라데이션 블렌딩, 레퍼런스: {ref_path.name}", file=sys.stderr)
    else:
        init_image = user_image

    # ── 모델 로드 (폴백 지원) ──
    pipe = None
    for model_id in MODEL_IDS:
        try:
            print(f"[INFO] 모델 로딩 중: {model_id}...", file=sys.stderr)
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
            print(f"[INFO] 모델 로드 성공: {model_id}", file=sys.stderr)
            break
        except Exception as e:
            print(f"[WARN] {model_id} 로드 실패: {e}, 다음 모델 시도...", file=sys.stderr)
            continue

    if pipe is None:
        return {"error": "사용 가능한 모델이 없습니다."}

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)

    # ── IP-Adapter (GPU만) ──
    if use_ip_adapter:
        try:
            pipe.load_ip_adapter(
                "h94/IP-Adapter",
                subfolder="models",
                weight_name="ip-adapter_sd15.bin",
            )
            pipe.set_ip_adapter_scale(0.6)
            print("[INFO] IP-Adapter 로드 성공", file=sys.stderr)
        except Exception as e:
            print(f"[WARN] IP-Adapter 로드 실패: {e}", file=sys.stderr)
            use_ip_adapter = False

    # 메모리 최적화
    if device == "cpu":
        pipe.enable_attention_slicing()
    else:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pipe.enable_attention_slicing()

    # ══════════════════════════════════════
    # 1차 패스: 캐릭터 스타일 전신 생성
    # ══════════════════════════════════════
    print("[INFO] === 1차 패스: 전신 캐릭터 생성 ===", file=sys.stderr)
    gen_kwargs = dict(
        prompt=prompt_body,
        negative_prompt=negative_prompt,
        image=init_image,
        strength=strength_body,
        guidance_scale=guidance,
        num_inference_steps=steps_body,
    )

    if use_ip_adapter and ref_path:
        ref_image = Image.open(ref_path).convert("RGB").resize(size, Image.LANCZOS)
        gen_kwargs["ip_adapter_image"] = ref_image

    result = pipe(**gen_kwargs)
    pass1_image = result.images[0]

    # ══════════════════════════════════════
    # 2차 패스: 얼굴 영역 사용자 특징 복원
    # ══════════════════════════════════════
    print("[INFO] === 2차 패스: 얼굴 복원 ===", file=sys.stderr)

    # 생성된 캐릭터 + 사용자 얼굴을 합성한 초기 이미지
    face_init = build_face_init(pass1_image, user_image, size)

    face_kwargs = dict(
        prompt=prompt_face,
        negative_prompt=negative_prompt,
        image=face_init,
        strength=strength_face,
        guidance_scale=guidance,
        num_inference_steps=steps_face,
    )

    result2 = pipe(**face_kwargs)
    output_image = result2.images[0]

    # ── 후처리 ──
    output_image = output_image.filter(ImageFilter.SHARPEN)
    output_image = ImageEnhance.Contrast(output_image).enhance(1.05)

    output_image.save(output_path, format="PNG")

    buf = io.BytesIO()
    output_image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    print("[INFO] === 생성 완료 ===", file=sys.stderr)
    return {"success": True, "outputPath": output_path, "imageBase64": b64}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="사용자 얼굴 이미지 경로")
    parser.add_argument("character_id", help="매칭된 캐릭터 ID")
    parser.add_argument("output_path", help="출력 이미지 저장 경로")
    parser.add_argument("--test_mode", action="store_true", help="빠른 테스트")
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
