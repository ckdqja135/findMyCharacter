import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Find My Character",
  description: "얼굴 사진으로 나와 닮은 캐릭터를 찾고, 캐릭터화 이미지를 만들어보세요!",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
