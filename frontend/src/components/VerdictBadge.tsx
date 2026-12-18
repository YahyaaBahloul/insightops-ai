"use client";

import {
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  ShieldAlert,
} from "lucide-react";
import type { EpistemicStatus } from "@/lib/types";

interface VerdictBadgeProps {
  verdict: EpistemicStatus;
  size?: "sm" | "md" | "lg";
}

const VERDICT_STYLES: Record<
  EpistemicStatus,
  {
    bg: string;
    border: string;
    text: string;
    dot: string;
    label: string;
  }
> = {
  VERIFIED: {
    bg: "bg-emerald-500/12",
    border: "border-emerald-500/35",
    text: "text-emerald-300",
    dot: "bg-emerald-400",
    label: "VERIFIED",
  },
  REFUTED: {
    bg: "bg-amber-500/12",
    border: "border-amber-500/35",
    text: "text-amber-300",
    dot: "bg-amber-400",
    label: "REFUTED",
  },
  CONTRADICTED: {
    bg: "bg-rose-500/15",
    border: "border-rose-500/40",
    text: "text-rose-300",
    dot: "bg-rose-400",
    label: "CONTRADICTED",
  },
  INSUFFICIENT_EVIDENCE: {
    bg: "bg-slate-500/15",
    border: "border-slate-400/35",
    text: "text-slate-300",
    dot: "bg-slate-400",
    label: "INSUFFICIENT_EVIDENCE",
  },
};

export function VerdictBadge({ verdict, size = "md" }: VerdictBadgeProps) {
  const style = VERDICT_STYLES[verdict];
  const sizeClass =
    size === "sm"
      ? "px-2 py-0.5 text-[10px] gap-1"
      : size === "lg"
        ? "px-3.5 py-1.5 text-xs gap-2 tracking-wider"
        : "px-2.5 py-1 text-[11px] gap-1.5";
  const iconSize = size === "sm" ? 11 : size === "lg" ? 15 : 13;

  const Icon =
    verdict === "VERIFIED"
      ? CheckCircle2
      : verdict === "CONTRADICTED"
        ? ShieldAlert
        : verdict === "REFUTED"
          ? AlertTriangle
          : HelpCircle;

  return (
    <span
      className={`inline-flex items-center rounded-md border font-mono font-semibold uppercase tracking-wide ${style.bg} ${style.border} ${style.text} ${sizeClass}`}
    >
      <Icon size={iconSize} className="shrink-0" />
      <span>{style.label}</span>
    </span>
  );
}
