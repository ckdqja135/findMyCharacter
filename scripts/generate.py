"""
사용자 얼굴 이미지 + 캐릭터 스타일 → 3D 캐릭터화 이미지 생성.

사용법 (subprocess에서 호출됨):
  python scripts/generate.py <image_path> <character_id> <output_path> [--test_mode]

핵심 전략:
  - IP-Adapter로 캐릭터 레퍼런스 스타일 주입 (GPU/CPU 모두 지원)
  - 낮은 img2img strength로 사용자 얼굴 특징 최대 보존
  - OpenCV 얼굴 감지로 정밀한 얼굴 영역 합성
  - 2-pass: 1차 전신 스타일 변환, 2차 얼굴 디테일 복원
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

MODEL_IDS = [
    "Lykon/dreamshaper-8",
    "Lykon/DreamShaper",
    "runwayml/stable-diffusion-v1-5",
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


def detect_face(image: Image.Image) -> dict | None:
    """OpenCV Haar Cascade로 얼굴 영역 감지. 상대좌표(0~1) 반환."""
    try:
        import cv2
        img_arr = np.array(image)
        gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        if len(faces) > 0:
            x, y, w, h = faces[0]
            img_h, img_w = img_arr.shape[:2]

            # 안경 착용 감지: 얼굴 영역 내 눈 감지 비교
            face_roi = gray[y:y+h, x:x+w]
            eye_glass = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
            eye_bare = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_eye.xml")
            found_with_glasses = eye_glass.detectMultiScale(face_roi, 1.1, 3)
            found_bare = eye_bare.detectMultiScale(face_roi, 1.1, 3)
            # 안경 캐스케이드에서만 감지되면 안경 착용
            has_glasses = len(found_with_glasses) >= 2 and len(found_bare) == 0

            return {
                "x": float(x) / img_w,
                "y": float(y) / img_h,
                "w": float(w) / img_w,
                "h": float(h) / img_h,
                "glasses": has_glasses,
            }
    except ImportError:
        print("[WARN] OpenCV 미설치, 기본 얼굴 위치 사용", file=sys.stderr)
    except Exception as e:
        print(f"[WARN] 얼굴 감지 실패: {e}", file=sys.stderr)
    return None


def build_gradient_blend(
    user_image: Image.Image,
    ref_image: Image.Image,
    size: tuple[int, int],
    face_info: dict | None = None,
) -> Image.Image:
    """얼굴 영역은 사용자 비중 높고, 나머지는 캐릭터 비중 높게."""
    w, h = size
    ref_resized = ref_image.resize(size, Image.LANCZOS)
    user_resized = user_image.resize(size, Image.LANCZOS)

    gradient = np.zeros((h, w), dtype=np.float32)

    if face_info:
        fcx = face_info["x"] + face_info["w"] / 2
        fcy = face_info["y"] + face_info["h"] / 2
        fw = face_info["w"] * 1.6
        fh = face_info["h"] * 1.6

        cx_px, cy_px = int(fcx * w), int(fcy * h)
        rx_px, ry_px = max(int(fw * w / 2), 1), max(int(fh * h / 2), 1)

        for y_pos in range(h):
            for x_pos in range(w):
                dist = ((y_pos - cy_px) / ry_px) ** 2 + ((x_pos - cx_px) / rx_px) ** 2
                if dist < 1.0:
                    gradient[y_pos, x_pos] = 0.85 * (1 - dist ** 0.5)
    else:
        for y_pos in range(h):
            if y_pos < h * 0.35:
                gradient[y_pos, :] = 0.80
            elif y_pos < h * 0.65:
                t = (y_pos - h * 0.35) / (h * 0.3)
                gradient[y_pos, :] = 0.80 * (1 - t)

    user_arr = np.array(user_resized, dtype=np.float32)
    ref_arr = np.array(ref_resized, dtype=np.float32)
    mask = gradient[:, :, np.newaxis]
    blended_arr = user_arr * mask + ref_arr * (1 - mask)
    return Image.fromarray(blended_arr.astype(np.uint8))


def build_face_init(
    generated: Image.Image,
    user_image: Image.Image,
    size: tuple[int, int],
    face_info: dict | None = None,
) -> Image.Image:
    """2차 패스용: 생성된 캐릭터 몸체 + 사용자 얼굴 영역 강하게 합성."""
    w, h = size
    user_resized = user_image.resize(size, Image.LANCZOS)
    mask = np.zeros((h, w), dtype=np.float32)

    if face_info:
        fcx = face_info["x"] + face_info["w"] / 2
        fcy = face_info["y"] + face_info["h"] / 2
        fw = face_info["w"] * 1.4
        fh = face_info["h"] * 1.4

        cx_px, cy_px = int(fcx * w), int(fcy * h)
        rx_px, ry_px = max(int(fw * w / 2), 1), max(int(fh * h / 2), 1)
    else:
        cy_px, cx_px = int(h * 0.28), int(w * 0.5)
        ry_px, rx_px = int(h * 0.25), int(w * 0.35)

    for y_pos in range(h):
        for x_pos in range(w):
            dist = ((y_pos - cy_px) / ry_px) ** 2 + ((x_pos - cx_px) / rx_px) ** 2
            if dist < 1.0:
                mask[y_pos, x_pos] = 0.85 * (1 - dist ** 0.5)

    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=15))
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

    # 프롬프트는 얼굴 감지 후 구성 (안경 등 특징 반영)
    negative_prompt = (
        "2d, flat, anime, drawn, sketch, painting, illustration, lineart, "
        "dark, scary, horror, nsfw, deformed, ugly, blurry, "
        "low quality, worst quality, watermark, text, signature, "
        "cropped, half body, upper body only, portrait, headshot, "
        "realistic human, photograph, wrinkles, blemishes"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # strength를 낮춰 사용자 얼굴 보존, 스타일은 프롬프트+모델로 적용
    if test_mode:
        size = (512, 512)
        steps_body = 20
        steps_face = 12
        guidance = 7.5
        strength_body = 0.60
        strength_face = 0.15
    elif device == "cpu":
        size = (512, 512)
        steps_body = 25
        steps_face = 15
        guidance = 7.5
        strength_body = 0.60
        strength_face = 0.15
    else:
        size = (512, 512)
        steps_body = 30
        steps_face = 18
        guidance = 7.5
        strength_body = 0.55
        strength_face = 0.12

    print(f"[INFO] 디바이스: {device}, 테스트모드: {test_mode}", file=sys.stderr)
    print(f"[INFO] 캐릭터: {char['name']}", file=sys.stderr)
    print(f"[INFO] 1차(전신): {steps_body}스텝 str={strength_body} / "
          f"2차(얼굴): {steps_face}스텝 str={strength_face}", file=sys.stderr)

    # ── 사용자 이미지 로드 + 얼굴 감지 ──
    user_image = Image.open(image_path).convert("RGB").resize(size, Image.LANCZOS)
    face_info = detect_face(user_image)
    # ── 감지된 얼굴 특징 → 프롬프트에 반영 ──
    face_feature_prompt = ""
    if face_info:
        print(f"[INFO] 얼굴 감지 성공: "
              f"x={face_info['x']:.2f} y={face_info['y']:.2f} "
              f"w={face_info['w']:.2f} h={face_info['h']:.2f}", file=sys.stderr)
        if face_info.get("glasses"):
            face_feature_prompt = "wearing glasses, "
            print("[INFO] 안경 감지 → 프롬프트에 안경 추가", file=sys.stderr)
    else:
        print("[INFO] 얼굴 감지 실패, 기본 위치 사용", file=sys.stderr)

    # ── 프롬프트 구성 (얼굴 특징 포함) ──
    prompt_body = (
        f"{prompt_keywords}, {face_feature_prompt}"
        f"color palette {colors}, "
        "3D rendered, CGI, glossy plastic skin, "
        "chibi proportions, big head small body, "
        "toy figure, blind box style, "
        "masterpiece, best quality"
    )

    prompt_face = (
        f"{prompt_keywords}, {face_feature_prompt}"
        f"color palette {colors}, "
        "3D rendered chibi face, glossy skin, "
        "big sparkling eyes, toy figure, "
        "masterpiece, best quality"
    )

    # ── 레퍼런스 이미지 ──
    ref_path = find_reference_image(character_id)
    ref_image_pil = None

    if ref_path:
        ref_image_pil = Image.open(ref_path).convert("RGB")
        init_image = build_gradient_blend(user_image, ref_image_pil, size, face_info)
        print(f"[INFO] 얼굴 감지 기반 그라데이션 블렌딩: {ref_path.name}", file=sys.stderr)
    else:
        init_image = user_image

    # ── 모델 로드 ──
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

    scheduler_config = dict(pipe.scheduler.config)
    scheduler_config["algorithm_type"] = "dpmsolver++"
    scheduler_config["final_sigmas_type"] = "sigma_min"
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(scheduler_config)
    pipe = pipe.to(device)

    # ── 메모리 최적화 ──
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

    result = pipe(**gen_kwargs)
    pass1_image = result.images[0]

    # ══════════════════════════════════════
    # 2차 패스: 얼굴 영역 사용자 특징 복원
    #   - 매우 낮은 strength로 원본 얼굴 구조 최대 보존
    #   - 감지된 얼굴 위치로 정밀 합성
    # ══════════════════════════════════════
    print("[INFO] === 2차 패스: 얼굴 복원 ===", file=sys.stderr)

    face_init = build_face_init(pass1_image, user_image, size, face_info)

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
