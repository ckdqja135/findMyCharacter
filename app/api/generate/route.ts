import { NextRequest, NextResponse } from "next/server";
import { writeFile, unlink, mkdir } from "fs/promises";
import { existsSync } from "fs";
import { join } from "path";
import { execFile } from "child_process";
import { randomUUID } from "crypto";

const MAX_SIZE = 10 * 1024 * 1024;
const TMP_DIR = join(process.cwd(), ".tmp");
const PYTHON = process.env.PYTHON_PATH || "python";
const TEST_MODE = process.env.TEST_MODE === "true";

async function ensureTmpDir() {
  if (!existsSync(TMP_DIR)) {
    await mkdir(TMP_DIR, { recursive: true });
  }
}

function runPython(scriptPath: string, args: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(
      PYTHON,
      [scriptPath, ...args],
      {
        maxBuffer: 50 * 1024 * 1024,  // 50MB (base64 이미지 포함)
        timeout: 600_000,              // 10분 (CPU 생성 시 오래 걸림)
        env: { ...process.env, PYTHONIOENCODING: "utf-8" },
      },
      (error, stdout, stderr) => {
        if (stderr) console.error("[generate.py stderr]", stderr);
        if (error) return reject(new Error(stderr || error.message));
        resolve(stdout.trim());
      }
    );
  });
}

export async function POST(request: NextRequest) {
  let tmpInputPath: string | null = null;
  let tmpOutputPath: string | null = null;

  try {
    const formData = await request.formData();
    const file = formData.get("image") as File | null;
    const characterId = formData.get("characterId") as string | null;

    if (!file) {
      return NextResponse.json({ error: "이미지를 업로드해주세요." }, { status: 400 });
    }
    if (!characterId) {
      return NextResponse.json({ error: "캐릭터 ID가 필요합니다." }, { status: 400 });
    }
    if (file.size > MAX_SIZE) {
      return NextResponse.json({ error: "파일 크기는 10MB 이하여야 합니다." }, { status: 400 });
    }

    await ensureTmpDir();
    const uuid = randomUUID();
    const ext = file.name.split(".").pop() || "png";
    tmpInputPath = join(TMP_DIR, `input_${uuid}.${ext}`);
    tmpOutputPath = join(TMP_DIR, `output_${uuid}.png`);

    const bytes = new Uint8Array(await file.arrayBuffer());
    await writeFile(tmpInputPath, bytes);

    // Python generate 스크립트 실행
    const scriptPath = join(process.cwd(), "scripts", "generate.py");
    const args = [tmpInputPath, characterId, tmpOutputPath];
    if (TEST_MODE) args.push("--test_mode");

    const stdout = await runPython(scriptPath, args);
    const result = JSON.parse(stdout);

    if (result.error) {
      return NextResponse.json({ error: result.error }, { status: 500 });
    }

    return NextResponse.json({ imageBase64: result.imageBase64 });
  } catch (err: any) {
    console.error("[/api/generate] Error:", err);
    return NextResponse.json(
      { error: err.message || "이미지 생성 중 오류가 발생했습니다." },
      { status: 500 }
    );
  } finally {
    if (tmpInputPath) unlink(tmpInputPath).catch(() => {});
    if (tmpOutputPath) unlink(tmpOutputPath).catch(() => {});
  }
}
