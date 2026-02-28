"use client";

import { useState, useRef, useCallback } from "react";

// ── 타입 ──
interface CharacterMatch {
  id: string;
  name: string;
  score: number;
  thumbnail: string;
  description: string;
}

interface MatchResult {
  best: CharacterMatch;
  topK: CharacterMatch[];
}

// 캐릭터 id → 색상 매핑 (썸네일 없을 때 플레이스홀더)
const COLOR_MAP: Record<string, string> = {
  heartsping: "#FFB6C1",
  lolloping: "#87CEEB",
  aingping: "#FF8080",
  kikiping: "#FFD700",
  Charlesping: "#4169E1",
  Charmingping: "#00BFFF",
  Flitterping: "#87CEEB",
  Henryping: "#2E8B57",
  Scrubping: "#00BFFF",
  Shyping: "#9370DB",
  Silkyping: "#FF1493",
  Trotping: "#4169E1",
};

const EMOJI_MAP: Record<string, string> = {
  heartsping: "\u2764\ufe0f",
  lolloping: "\ud83d\udc93",
  aingping: "\ud83c\udf80",
  kikiping: "\ud83c\udf6d",
  Charlesping: "\ud83e\udd34",
  Charmingping: "\ud83c\udf80",
  Flitterping: "\u2728",
  Henryping: "\ud83d\udc51",
  Scrubping: "\ud83d\udcab",
  Shyping: "\ud83c\udf3c",
  Silkyping: "\ud83d\udc8e",
  Trotping: "\ud83d\udd76\ufe0f",
};

type Step = "upload" | "matching" | "matched" | "generating" | "done";

export default function Home() {
  const [step, setStep] = useState<Step>("upload");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string>("");
  const [matchResult, setMatchResult] = useState<MatchResult | null>(null);
  const [selectedId, setSelectedId] = useState<string>("");
  const [generatedImage, setGeneratedImage] = useState<string>("");
  const [error, setError] = useState<string>("");

  const inputRef = useRef<HTMLInputElement>(null);

  // ── 파일 선택 ──
  const handleFile = useCallback((f: File) => {
    if (!f.type.startsWith("image/")) {
      setError("이미지 파일만 업로드 가능합니다.");
      return;
    }
    if (f.size > 10 * 1024 * 1024) {
      setError("파일 크기는 10MB 이하여야 합니다.");
      return;
    }
    setError("");
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setMatchResult(null);
    setGeneratedImage("");
    setStep("upload");
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      const f = e.dataTransfer.files[0];
      if (f) handleFile(f);
    },
    [handleFile]
  );

  // ── 매칭 요청 ──
  const handleMatch = async () => {
    if (!file) return;
    setError("");
    setStep("matching");

    try {
      const form = new FormData();
      form.append("image", file);

      const res = await fetch("/api/match", { method: "POST", body: form });
      const data = await res.json();

      if (!res.ok || data.error) {
        throw new Error(data.error || "매칭 실패");
      }

      setMatchResult(data);
      setSelectedId(data.best.id);
      setStep("matched");
    } catch (err: any) {
      setError(err.message);
      setStep("upload");
    }
  };

  // ── 생성 요청 ──
  const handleGenerate = async () => {
    if (!file || !selectedId) return;
    setError("");
    setStep("generating");

    try {
      const form = new FormData();
      form.append("image", file);
      form.append("characterId", selectedId);

      const res = await fetch("/api/generate", { method: "POST", body: form });
      const data = await res.json();

      if (!res.ok || data.error) {
        throw new Error(data.error || "이미지 생성 실패");
      }

      setGeneratedImage(`data:image/png;base64,${data.imageBase64}`);
      setStep("done");
    } catch (err: any) {
      setError(err.message);
      setStep("matched");
    }
  };

  // ── 다운로드 ──
  const handleDownload = () => {
    if (!generatedImage) return;
    const a = document.createElement("a");
    a.href = generatedImage;
    a.download = `my-character-${selectedId}.png`;
    a.click();
  };

  // ── 리셋 ──
  const handleReset = () => {
    setStep("upload");
    setFile(null);
    setPreview("");
    setMatchResult(null);
    setSelectedId("");
    setGeneratedImage("");
    setError("");
  };

  return (
    <div className="container">
      <h1>Find My Character</h1>
      <p className="subtitle">
        얼굴 사진을 올리면 나와 닮은 캐릭터를 찾아드려요
      </p>

      {/* ── 업로드 영역 ── */}
      <div
        className={`upload-zone ${preview ? "has-image" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDrop={handleDrop}
        onDragOver={(e) => e.preventDefault()}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleFile(f);
          }}
        />
        {preview ? (
          <img src={preview} alt="미리보기" />
        ) : (
          <>
            <div style={{ fontSize: "2.5rem", marginBottom: 8 }}>
              {"\ud83d\udcf7"}
            </div>
            <p className="upload-label">
              클릭하거나 이미지를 드래그해서 업로드하세요
            </p>
          </>
        )}
      </div>

      {error && <div className="error">{error}</div>}

      {/* ── 액션 버튼 ── */}
      {step === "upload" && file && (
        <div className="actions">
          <button className="btn btn-primary" onClick={handleMatch}>
            캐릭터 매칭 시작
          </button>
          <button className="btn btn-outline" onClick={handleReset}>
            다시 선택
          </button>
        </div>
      )}

      {/* ── 매칭 중 ── */}
      {step === "matching" && (
        <div className="loading">
          <div className="spinner" />
          <p className="loading-text">얼굴을 분석하고 있어요...</p>
        </div>
      )}

      {/* ── 매칭 결과 ── */}
      {(step === "matched" || step === "generating" || step === "done") &&
        matchResult && (
          <div className="match-section">
            <p className="match-title">
              나와 닮은 캐릭터 Top {matchResult.topK.length}
            </p>
            <div className="character-cards">
              {matchResult.topK.map((char) => (
                <div
                  key={char.id}
                  className={`character-card ${
                    selectedId === char.id ? "selected" : ""
                  }`}
                  onClick={() => {
                    if (step === "matched") setSelectedId(char.id);
                  }}
                >
                  <div
                    className="thumb-placeholder"
                    style={{
                      background: COLOR_MAP[char.id] || "#ddd",
                    }}
                  >
                    {char.thumbnail ? (
                      <img
                        src={char.thumbnail}
                        alt={char.name}
                        style={{
                          width: "100%",
                          height: "100%",
                          objectFit: "cover",
                          borderRadius: "inherit",
                        }}
                      />
                    ) : (
                      EMOJI_MAP[char.id] || "?"
                    )}
                  </div>
                  <p className="name">{char.name}</p>
                  <p className="score">
                    유사도 {(char.score * 100).toFixed(1)}%
                  </p>
                  <p className="desc">{char.description}</p>
                </div>
              ))}
            </div>

            {step === "matched" && (
              <div className="actions">
                <button className="btn btn-primary" onClick={handleGenerate}>
                  이 캐릭터로 생성하기
                </button>
                <button className="btn btn-outline" onClick={handleReset}>
                  처음부터 다시
                </button>
              </div>
            )}
          </div>
        )}

      {/* ── 생성 중 ── */}
      {step === "generating" && (
        <div className="loading">
          <div className="spinner" />
          <p className="loading-text">
            캐릭터 이미지를 생성하고 있어요...
            <br />
            <small style={{ color: "#aaa" }}>
              GPU 환경에서 약 30초, CPU에서 수 분 소요될 수 있습니다
            </small>
          </p>
        </div>
      )}

      {/* ── 결과 ── */}
      {step === "done" && generatedImage && (
        <div className="result-section">
          <p className="match-title">나만의 캐릭터 완성!</p>
          <img
            className="result-image"
            src={generatedImage}
            alt="생성된 캐릭터"
          />
          <div className="actions">
            <button className="btn btn-primary" onClick={handleDownload}>
              다운로드
            </button>
            <button className="btn btn-outline" onClick={handleReset}>
              다시 해보기
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
