import React from "react";
import {
  BarChart3,
  Blocks,
  Leaf,
  Menu,
  Moon,
  Radio,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import { api } from "./api";
import type { HealthResponse } from "./types";
import { BondTraceView } from "./components/BondTraceView";
import { BenchmarksView } from "./components/BenchmarksView";
import { ScreeningView } from "./components/ScreeningView";
import { AuditView } from "./components/AuditView";
import { Badge, cn } from "./components/ui";

type TabId = "trace" | "benchmarks" | "screening" | "audit";

const NAV_ITEMS: Array<{
  id: TabId;
  label: string;
  caption: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  {
    id: "trace",
    label: "Bond Trace & XAI",
    caption: "SHAP waterfall & sensor lineage",
    icon: Radio,
  },
  {
    id: "benchmarks",
    label: "Model Benchmarks",
    caption: "Baselines, FedAvg & carbon Δ",
    icon: BarChart3,
  },
  {
    id: "screening",
    label: "FL Screening Monitor",
    caption: "100-round norm & quorum guard",
    icon: ShieldCheck,
  },
  {
    id: "audit",
    label: "Fabric Audit Trail",
    caption: "Commitments & tamper verifier",
    icon: Blocks,
  },
];

export default function App() {
  const [tab, setTab] = React.useState<TabId>("trace");
  const [mobileOpen, setMobileOpen] = React.useState(false);
  const [dark, setDark] = React.useState(() => {
    const saved = localStorage.getItem("greenfed-theme");
    return saved ? saved === "dark" : true;
  });
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [selectedModel, setSelectedModel] = React.useState("fabric_2_fixed");

  React.useEffect(() => {
    const root = document.documentElement;
    if (dark) root.classList.add("dark");
    else root.classList.remove("dark");
    localStorage.setItem("greenfed-theme", dark ? "dark" : "light");
  }, [dark]);

  React.useEffect(() => {
    api
      .health()
      .then((res) => {
        setHealth(res);
        if (res.models.length > 0 && !res.models.some((m) => m.key === selectedModel)) {
          setSelectedModel(res.models[0].key);
        }
      })
      .catch(console.error);
  }, []);

  const SidebarContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <div className="flex items-center gap-2.5 px-2 py-2">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-500 ring-1 ring-emerald-500/30">
            <Leaf className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
              GreenFed-XAI
            </div>
            <div className="text-[11px] text-slate-500 dark:text-slate-400">
              ESG Bond Pricing · Phase 7
            </div>
          </div>
        </div>

        <nav className="mt-6 space-y-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setTab(item.id);
                  setMobileOpen(false);
                }}
                className={cn(
                  "flex w-full items-start gap-3 rounded-xl px-3 py-2.5 text-left transition",
                  active
                    ? "bg-emerald-500/12 text-emerald-700 ring-1 ring-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300"
                    : "text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-slate-800/50 dark:hover:text-slate-200"
                )}
              >
                <Icon className={cn("mt-0.5 h-4 w-4 shrink-0", active && "text-emerald-500")} />
                <div>
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div className="text-[11px] opacity-75">{item.caption}</div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="space-y-2 rounded-xl border border-slate-200/80 bg-slate-50/80 p-3 text-[11px] dark:border-slate-800 dark:bg-slate-900/60">
        <div className="flex items-center justify-between">
          <span className="font-semibold text-slate-700 dark:text-slate-200">Runtime Status</span>
          <Badge variant={health ? "emerald" : "amber"}>
            {health ? "API Connected" : "Connecting..."}
          </Badge>
        </div>
        <div className="text-slate-500 dark:text-slate-400">
          8 Virtual Banks · 10,000 Bonds · Fabric 2.5.16
        </div>
        {health && (
          <div className="truncate font-mono text-[10px] text-slate-400">
            {health.background_version}
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <div className="flex min-h-screen">
        {/* Desktop Sidebar */}
        <aside className="hidden w-64 shrink-0 border-r border-slate-200/80 bg-white/80 backdrop-blur-xs lg:block dark:border-slate-800/90 dark:bg-[#0b111a]/90">
          <div className="sticky top-0 h-screen">{SidebarContent}</div>
        </aside>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <div
              className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs"
              onClick={() => setMobileOpen(false)}
            />
            <aside className="relative z-10 w-68 border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-[#0b111a]">
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="absolute top-3 right-3 rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
              {SidebarContent}
            </aside>
          </div>
        )}

        {/* Main Workspace */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-slate-200/80 bg-white/85 px-4 py-3 backdrop-blur-md sm:px-6 dark:border-slate-800/80 dark:bg-[#080d14]/85">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-lg border border-slate-200 p-1.5 text-slate-600 lg:hidden dark:border-slate-700 dark:text-slate-300"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                  {NAV_ITEMS.find((n) => n.id === tab)?.label}
                </span>
                <span className="hidden text-xs text-slate-400 sm:inline">·</span>
                <span className="hidden text-xs text-slate-500 sm:inline dark:text-slate-400">
                  Seed 42 · Paper-Size Portfolio
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <Badge variant="emerald" className="hidden sm:inline-flex">
                SHAP Tol ≤ {health?.tolerance_bp ?? 1.0} bp
              </Badge>
              <button
                type="button"
                onClick={() => setDark((d) => !d)}
                aria-label="Toggle color theme"
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
              >
                {dark ? <Sun className="h-3.5 w-3.5 text-amber-400" /> : <Moon className="h-3.5 w-3.5" />}
                <span className="hidden sm:inline">{dark ? "Light" : "Dark"}</span>
              </button>
            </div>
          </header>

          <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6">
            {tab === "trace" && (
              <BondTraceView
                models={health?.models ?? []}
                selectedModel={selectedModel}
                onModelChange={setSelectedModel}
              />
            )}
            {tab === "benchmarks" && <BenchmarksView />}
            {tab === "screening" && <ScreeningView />}
            {tab === "audit" && <AuditView />}
          </main>
        </div>
      </div>
    </div>
  );
}

