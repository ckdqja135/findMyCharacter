import { NextRequest, NextResponse } from "next/server";
import { writeFile, unlink, mkdir } from "fs/promises";
import { existsSync } from "fs";
import { join } from "path";
import { execFile } from "child_process";
import { randomUUID } from "crypto";

const MAX_SIZE = 10 * 1024 * 1024; // 10 MB
const TMP_DIR = join(process.cwd(), ".tmp");
const PYTHON = process.env.PYTHON_PATH || "python";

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
      { maxBuffer: 10 * 1024 * 1024, timeout: 120_000, env: { ...process.env, PYTHONIOENCODING: "utf-8" } },
      (error, stdout, stderr) => {
        if (stderr) console.error("[match.py stderr]", stderr);
        if (error) return reject(new Error(stderr || error.message));
        resolve(stdout.trim());
      }
    );
  });
}

export async function POST(request: NextRequest) {
  let tmpPath: string | null = null;

  try {
    const formData = await request.formData();
    const file = formData.get("image") as File | null;

    if (!file) {
      return NextResponse.json({ error: "이미지를 업로드해주세요." }, { status: 400 });
    }

    if (file.size > MAX_SIZE) {
      return NextResponse.json({ error: "파일 크기는 10MB 이하여야 합니다." }, { status: 400 });
    }

    if (!file.type.startsWith("image/")) {
      return NextResponse.json({ error: "이미지 파일만 업로드 가능합니다." }, { status: 400 });
    }

    // 임시 파일 저장 (처리 후 즉시 삭제)
    await ensureTmpDir();
    const ext = file.name.split(".").pop() || "png";
    tmpPath = join(TMP_DIR, `${randomUUID()}.${ext}`);

    const bytes = new Uint8Array(await file.arrayBuffer());
    await writeFile(tmpPath, bytes);

    // Python match 스크립트 실행
    const scriptPath = join(process.cwd(), "scripts", "match.py");
    const stdout = await runPython(scriptPath, [tmpPath, "--top_k", "3"]);

    const result = JSON.parse(stdout);
    if (result.error) {
      return NextResponse.json({ error: result.error }, { status: 500 });
    }

    return NextResponse.json(result);
  } catch (err: any) {
    console.error("[/api/match] Error:", err);
    return NextResponse.json(
      { error: err.message || "매칭 처리 중 오류가 발생했습니다." },
      { status: 500 }
    );
  } finally {
    // 임시 파일 즉시 삭제
    if (tmpPath) {
      unlink(tmpPath).catch(() => {});
    }
  }
}
