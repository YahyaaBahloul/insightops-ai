import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "InsightOps AI — Neuro-Symbolic Audit Workspace",
  description:
    "Local-first neuro-symbolic multi-agent enterprise audit and BI verification workspace (Le Detective & Le Juge).",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#090d16] text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
