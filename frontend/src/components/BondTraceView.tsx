import React from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ReferenceLine,
  AreaChart,
  Area,
} from "recharts";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  FileCheck2,
  Leaf,
  Radio,
  RotateCcw,
  Search,
  ShieldCheck,
  Sliders,
} from "lucide-react";
import { api } from "../api";
import type {
  BondListItem,
  BondTraceResponse,
  ExplainResponse,
  ModelOption,
} from "../types";
import { Badge, Card, CardHeader, HashPill, StatTile, cn } from "./ui";

interface Props {
  models: ModelOption[];
  selectedModel: string;
  onModelChange: (key: string) => void;
}

export function BondTraceView({ models, selectedModel, onModelChange }: Props) {
  const [split, setSplit] = React.useState("test");
  const [bank, setBank] = React.useState("ALL");
  const [search, setSearch] = React.useState("");
  const [missingOnly, setMissingOnly] = React.useState(false);
  const [bonds, setBonds] = React.useState<BondListItem[]>([]);
  const [totalBonds, setTotalBonds] = React.useState(0);
  const [selectedBondId, setSelectedBondId] = React.useState("P009-B00");
  const [trace, setTrace] = React.useState<BondTraceResponse | null>(null);
  const [loadingTrace, setLoadingTrace] = React.useState(true);
  const [whatIf, setWhatIf] = React.useState<Record<string, number> | null>(null);
  const [whatIfResult, setWhatIfResult] = React.useState<ExplainResponse | null>(null);
  const [whatIfBusy, setWhatIfBusy] = React.useState(false);
  const [savedPath, setSavedPath] = React.useState<string | null>(null);

  React.useEffect(() => {
    let active = true;
    api
      .bonds({ split, bank, search, missing_only: missingOnly, limit: 60 })
      .then((res) => {
        if (!active) return;
        setBonds(res.items);
        setTotalBonds(res.total);
      })
      .catch(console.error);
    return () => {
      active = false;
    };
  }, [split, bank, search, missingOnly]);

  React.useEffect(() => {
    let active = true;
    setLoadingTrace(true);
    setSavedPath(null);
    api
      .trace(selectedBondId, selectedModel)
      .then((res) => {
        if (!active) return;
        setTrace(res);
        setWhatIf(res.inputs);
        setWhatIfResult(null);
      })
      .catch(console.error)
      .finally(() => {
        if (active) setLoadingTrace(false);
      });
    return () => {
      active = false;
    };
  }, [selectedBondId, selectedModel]);

  React.useEffect(() => {
    if (!trace || !whatIf) return;
    const unchanged = Object.keys(trace.inputs).every(
      (k) => Math.abs(trace.inputs[k] - whatIf[k]) < 1e-9
    );
    if (unchanged) {
      setWhatIfResult(null);
      return;
    }
    const timer = setTimeout(() => {
      setWhatIfBusy(true);
      api
        .explain({
          model_key: selectedModel,
          rating_tier: whatIf.rating_tier,
          years_to_maturity: whatIf.years_to_maturity,
          coupon_pct: whatIf.coupon_pct,
          carbon_score: whatIf.carbon_score,
          controversies: whatIf.controversies,
        })
        .then(setWhatIfResult)
        .catch(console.error)
        .finally(() => setWhatIfBusy(false));
    }, 140);
    return () => clearTimeout(timer);
  }, [whatIf, selectedModel, trace]);

  const activeExplanation = whatIfResult?.explanation ?? trace?.explanation ?? null;
  const activeCurve = whatIfResult?.carbon_sensitivity ?? trace?.carbon_sensitivity ?? [];
  const isWhatIfActive = Boolean(whatIfResult);

  // Build Recharts floating waterfall data: [invisible base offset, visible magnitude]
  const waterfallData = React.useMemo(() => {
    if (!activeExplanation) return [];
    return activeExplanation.waterfall.map((w) => {
      if (w.kind === "base" || w.kind === "total") {
        return {
          name: w.step,
          offset: 0,
          bar: w.end,
          delta: w.delta,
          end: w.end,
          kind: w.kind,
        };
      }
      const lo = Math.min(w.start, w.end);
      const hi = Math.max(w.start, w.end);
      return {
        name: w.step,
        offset: lo,
        bar: hi - lo,
        delta: w.delta,
        end: w.end,
        kind: w.kind,
      };
    });
  }, [activeExplanation]);

  const handleSaveEvidence = async () => {
    if (!trace) return;
    const res = await api.saveEvidence(trace.bond.bond_id, selectedModel);
    setSavedPath(res.saved_path);
  };

  return (
    <div className="space-y-5">
      {/* Top Control & KPI Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-white">
            Bond Trace &amp; Exact SHAP Studio
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            End-to-end provenance: IoT device signature &rarr; verified carbon score &rarr; federated PyTorch model &rarr; exact Shapley attribution &rarr; Fabric receipt.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selectedModel}
            onChange={(e) => onModelChange(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 shadow-xs outline-none focus:border-emerald-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            {models.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={handleSaveEvidence}
            disabled={!trace}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white shadow-xs transition hover:bg-emerald-500 disabled:opacity-50"
          >
            <Download className="h-3.5 w-3.5" />
            Save Evidence Bundle
          </button>
        </div>
      </div>

      {savedPath && (
        <div className="flex items-center justify-between rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-700 dark:text-emerald-300">
          <span>
            Saved Phase 7 trace &amp; SHAP bundle to{" "}
            <code className="font-mono font-semibold">{savedPath}</code>
          </span>
          <button
            type="button"
            onClick={() => setSavedPath(null)}
            className="text-emerald-600 hover:underline dark:text-emerald-300"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Left Bond Explorer */}
        <Card className="flex flex-col xl:col-span-4">
          <CardHeader
            title="Portfolio Bond Explorer"
            subtitle={`${totalBonds.toLocaleString()} matching bonds`}
            action={
              <button
                type="button"
                onClick={() => setSelectedBondId("P009-B00")}
                className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-[11px] font-medium text-emerald-700 hover:bg-emerald-500/20 dark:text-emerald-300"
              >
                Ref: P009-B00
              </button>
            }
          />
          <div className="space-y-2.5 border-b border-slate-100 p-3.5 dark:border-slate-800/80">
            <div className="relative">
              <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search bond ID, project (P009), bank..."
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-3 pl-8 text-xs text-slate-800 outline-none focus:border-emerald-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <select
                value={split}
                onChange={(e) => setSplit(e.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
              >
                <option value="test">Test Split (1,500)</option>
                <option value="validation">Validation Split (1,500)</option>
                <option value="train">Train Split (7,000)</option>
                <option value="ALL">All Bonds (10,000)</option>
              </select>
              <select
                value={bank}
                onChange={(e) => setBank(e.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900"
              >
                <option value="ALL">All 8 Banks</option>
                {Array.from({ length: 8 }, (_, i) => `Bank${i + 1}`).map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </div>
            <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
              <input
                type="checkbox"
                checked={missingOnly}
                onChange={(e) => setMissingOnly(e.target.checked)}
                className="rounded border-slate-300 accent-emerald-600"
              />
              Show missing/imputed carbon readings only
            </label>
          </div>

          <div className="max-h-[460px] divide-y divide-slate-100 overflow-y-auto dark:divide-slate-800/70">
            {bonds.map((b) => {
              const active = b.bond_id === selectedBondId;
              return (
                <button
                  key={b.bond_id}
                  type="button"
                  onClick={() => setSelectedBondId(b.bond_id)}
                  className={cn(
                    "flex w-full items-center justify-between px-4 py-2.5 text-left transition",
                    active
                      ? "bg-emerald-500/10 dark:bg-emerald-500/15"
                      : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                  )}
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                        {b.bond_id}
                      </span>
                      <Badge variant="neutral">{b.bank_id}</Badge>
                      {b.reading_missing && <Badge variant="amber">Imputed</Badge>}
                    </div>
                    <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                      Tier {b.rating_tier} · {b.years_to_maturity}y · Carbon{" "}
                      {b.carbon_score !== null ? b.carbon_score.toFixed(1) : "50.0 (imp)"}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="font-mono text-xs font-semibold text-slate-900 dark:text-slate-100">
                      {b.spread_bp.toFixed(1)} bp
                    </div>
                    <div className="text-[10px] text-slate-400">actual</div>
                  </div>
                </button>
              );
            })}
            {bonds.length === 0 && (
              <div className="p-6 text-center text-xs text-slate-400">
                No bonds match your current filter.
              </div>
            )}
          </div>
        </Card>

        {/* Right Provenance + SHAP + What-if Workspace */}
        <div className="space-y-5 xl:col-span-8">
          {loadingTrace || !trace || !activeExplanation ? (
            <Card className="flex h-72 items-center justify-center text-sm text-slate-400">
              Computing exact Shapley values and verifying sensor signature...
            </Card>
          ) : (
            <>
              {/* KPI Row */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <StatTile
                  label={isWhatIfActive ? "Simulated Spread" : "Predicted Spread"}
                  value={`${activeExplanation.predicted_bp.toFixed(2)} bp`}
                  hint={
                    isWhatIfActive
                      ? `Original: ${trace.bond.predicted_spread_bp.toFixed(2)} bp`
                      : `Yield ${trace.bond.bond_yield_pct.toFixed(2)}% vs ${trace.bond.benchmark_pct.toFixed(2)}%`
                  }
                  accent="emerald"
                  icon={<Activity className="h-4 w-4" />}
                />
                <StatTile
                  label="Actual Spread"
                  value={`${trace.bond.actual_spread_bp.toFixed(2)} bp`}
                  hint={`Error: ${(trace.bond.prediction_error_bp >= 0 ? "+" : "") + trace.bond.prediction_error_bp.toFixed(2)} bp`}
                  icon={<Leaf className="h-4 w-4" />}
                />
                <StatTile
                  label="SHAP Additivity Gap"
                  value={`${activeExplanation.additivity_error_bp.toExponential(1)} bp`}
                  hint={`Tolerance ≤ ${activeExplanation.tolerance_bp.toFixed(1)} bp`}
                  accent={activeExplanation.within_tolerance ? "cyan" : "rose"}
                  icon={<ShieldCheck className="h-4 w-4" />}
                />
                <StatTile
                  label="Oracle Reading"
                  value={
                    trace.reading.crypto_check.signature_valid
                      ? "Ed25519 Verified"
                      : "Missing / Imputed"
                  }
                  hint={
                    trace.bond.reading_age_minutes !== null
                      ? `Age ${trace.bond.reading_age_minutes} min · Seq #${trace.reading.envelope?.payload.sequence}`
                      : "Fallback training median (50.0)"
                  }
                  accent={trace.reading.crypto_check.signature_valid ? "emerald" : "amber"}
                  icon={<Radio className="h-4 w-4" />}
                />
              </div>

              {/* 6-Stage Provenance Trace Stepper */}
              <Card className="p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                      Verifiable Prediction Lineage
                    </span>
                    <Badge variant="emerald">{trace.bond.bond_id}</Badge>
                    <Badge variant="neutral">{trace.bond.bank_id}</Badge>
                  </div>
                  <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                    <span>Background:</span>
                    <code className="font-mono">{activeExplanation.background_version}</code>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/60">
                    <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                      <span>1. Registered Device</span>
                      <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                    </div>
                    <div className="mt-1.5 space-y-1 text-[11px] text-slate-500 dark:text-slate-400">
                      <div>
                        Device <strong className="text-slate-800 dark:text-slate-200">{trace.device.device_id}</strong> · Project{" "}
                        <strong className="text-slate-800 dark:text-slate-200">{trace.bond.project_id}</strong>
                      </div>
                      <HashPill label="PubKey" value={trace.device.registration?.public_key} chars={8} />
                    </div>
                  </div>

                  <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/60">
                    <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                      <span>2. Signed Carbon Reading</span>
                      {trace.reading.crypto_check.signature_valid ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                      ) : (
                        <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
                      )}
                    </div>
                    <div className="mt-1.5 space-y-1 text-[11px] text-slate-500 dark:text-slate-400">
                      <div>
                        Score:{" "}
                        <strong className="text-emerald-600 dark:text-emerald-400">
                          {trace.inputs.carbon_score.toFixed(2)}
                        </strong>{" "}
                        {trace.reading.rejected_events.length > 0 && (
                          <span className="text-amber-500">
                            ({trace.reading.rejected_events.length} jump rejected)
                          </span>
                        )}
                      </div>
                      <HashPill label="SHA" value={trace.reading.envelope?.reading_sha256} chars={8} />
                    </div>
                  </div>

                  <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-900/60">
                    <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                      <span>3. Federated Model &amp; Fabric</span>
                      <FileCheck2 className="h-3.5 w-3.5 text-cyan-500" />
                    </div>
                    <div className="mt-1.5 space-y-1 text-[11px] text-slate-500 dark:text-slate-400">
                      <div>
                        Round <strong>{trace.model.round}</strong> ·{" "}
                        {trace.ledger_receipts.phase6_round100_receipt
                          ? `Block #${trace.ledger_receipts.phase6_round100_receipt.block}`
                          : "Local Checkpoint"}
                      </div>
                      <HashPill label="Model" value={trace.model.model_hash} chars={8} />
                    </div>
                  </div>
                </div>
              </Card>

              {/* SHAP Waterfall + Live What-If Sliders */}
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                <Card className="lg:col-span-7">
                  <CardHeader
                    title={
                      <span className="flex items-center gap-2">
                        Exact SHAP Waterfall (bp)
                        {isWhatIfActive && <Badge variant="cyan">What-If Active</Badge>}
                      </span>
                    }
                    subtitle={`Base ${activeExplanation.base_value_bp.toFixed(2)} bp + Σ SHAP (${activeExplanation.sum_contributions_bp >= 0 ? "+" : ""}${activeExplanation.sum_contributions_bp.toFixed(2)} bp) = ${activeExplanation.predicted_bp.toFixed(2)} bp`}
                  />
                  <div className="h-80 p-3">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={waterfallData}
                        layout="vertical"
                        margin={{ top: 8, right: 24, left: 16, bottom: 8 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                        <XAxis
                          type="number"
                          tick={{ fontSize: 11, fill: "#94a3b8" }}
                          unit=" bp"
                        />
                        <YAxis
                          type="category"
                          dataKey="name"
                          width={132}
                          tick={{ fontSize: 11, fill: "#94a3b8" }}
                        />
                        <Tooltip
                          cursor={{ fill: "rgba(148,163,184,0.08)" }}
                          content={({ active, payload }) => {
                            if (!active || !payload?.length) return null;
                            const d = payload[0].payload;
                            return (
                              <div className="rounded-lg border border-slate-700 bg-slate-950/95 px-3 py-2 text-xs text-slate-100 shadow-lg">
                                <div className="font-semibold">{d.name}</div>
                                <div className="mt-1 font-mono">
                                  {d.kind === "base" || d.kind === "total"
                                    ? `Spread: ${d.end.toFixed(2)} bp`
                                    : `SHAP Δ: ${d.delta >= 0 ? "+" : ""}${d.delta.toFixed(2)} bp → ${d.end.toFixed(2)} bp`}
                                </div>
                              </div>
                            );
                          }}
                        />
                        <Bar dataKey="offset" stackId="wf" fill="transparent" />
                        <Bar dataKey="bar" stackId="wf" radius={[4, 4, 4, 4]}>
                          {waterfallData.map((entry, idx) => {
                            let color = "#64748b";
                            if (entry.kind === "positive") color = "#f43f5e";
                            if (entry.kind === "negative") color = "#10b981";
                            if (entry.kind === "total") color = "#06b6d4";
                            return <Cell key={idx} fill={color} />;
                          })}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 px-5 py-2.5 text-[11px] text-slate-500 dark:border-slate-800/80 dark:text-slate-400">
                    <span className="flex items-center gap-3">
                      <span className="inline-flex items-center gap-1">
                        <span className="h-2.5 w-2.5 rounded-xs bg-emerald-500" /> Lowers Spread
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <span className="h-2.5 w-2.5 rounded-xs bg-rose-500" /> Raises Spread
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <span className="h-2.5 w-2.5 rounded-xs bg-cyan-500" /> Final Prediction
                      </span>
                    </span>
                    <span>Explanations via Exact Shapley (M=5)</span>
                  </div>
                </Card>

                {/* Live What-If Simulator */}
                <Card className="lg:col-span-5">
                  <CardHeader
                    title={
                      <span className="flex items-center gap-1.5">
                        <Sliders className="h-3.5 w-3.5 text-emerald-500" />
                        What-If Feature Simulator
                      </span>
                    }
                    subtitle={whatIfBusy ? "Recomputing PyTorch + SHAP..." : "Drag sliders to test counterfactual spread"}
                    action={
                      isWhatIfActive && (
                        <button
                          type="button"
                          onClick={() => setWhatIf(trace.inputs)}
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-[11px] hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                        >
                          <RotateCcw className="h-3 w-3" /> Reset
                        </button>
                      )
                    }
                  />
                  {whatIf && (
                    <div className="space-y-3.5 p-4 text-xs">
                      {[
                        { key: "carbon_score", label: "Verified Carbon Score", min: 0, max: 100, step: 0.5 },
                        { key: "rating_tier", label: "Credit Rating Tier (0–4)", min: 0, max: 4, step: 1 },
                        { key: "years_to_maturity", label: "Years to Maturity", min: 2, max: 20, step: 1 },
                        { key: "coupon_pct", label: "Coupon Rate (%)", min: 1.5, max: 7.0, step: 0.05 },
                        { key: "controversies", label: "ESG Controversies", min: 0, max: 3, step: 1 },
                      ].map((cfg) => {
                        const contrib = activeExplanation.contributions.find(
                          (c) => c.feature === cfg.key
                        );
                        return (
                          <div key={cfg.key}>
                            <div className="mb-1 flex items-center justify-between">
                              <span className="font-medium text-slate-700 dark:text-slate-200">
                                {cfg.label}
                              </span>
                              <div className="flex items-center gap-2 font-mono">
                                <span className="text-slate-900 dark:text-white">
                                  {whatIf[cfg.key].toFixed(cfg.step < 1 ? 2 : 0)}
                                </span>
                                {contrib && (
                                  <span
                                    className={cn(
                                      "text-[11px]",
                                      contrib.shap_bp <= 0
                                        ? "text-emerald-600 dark:text-emerald-400"
                                        : "text-rose-600 dark:text-rose-400"
                                    )}
                                  >
                                    ({contrib.shap_bp >= 0 ? "+" : ""}
                                    {contrib.shap_bp.toFixed(1)} bp)
                                  </span>
                                )}
                              </div>
                            </div>
                            <input
                              type="range"
                              min={cfg.min}
                              max={cfg.max}
                              step={cfg.step}
                              value={whatIf[cfg.key]}
                              onChange={(e) =>
                                setWhatIf((prev) =>
                                  prev ? { ...prev, [cfg.key]: Number(e.target.value) } : prev
                                )
                              }
                              className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-emerald-500 dark:bg-slate-800"
                            />
                          </div>
                        );
                      })}
                    </div>
                  )}
                </Card>
              </div>

              {/* Carbon Sensitivity & Ledger Receipts Row */}
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                <Card className="lg:col-span-6">
                  <CardHeader
                    title="Carbon Score Sensitivity Curve"
                    subtitle="Predicted spread (bp) across carbon score 0–100, holding other features fixed"
                  />
                  <div className="h-56 p-3">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={activeCurve} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                        <defs>
                          <linearGradient id="carbonGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#10b981" stopOpacity={0.35} />
                            <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                        <XAxis dataKey="carbon_score" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                        <YAxis
                          domain={["auto", "auto"]}
                          tick={{ fontSize: 11, fill: "#94a3b8" }}
                          unit=" bp"
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#090d14",
                            border: "1px solid #1e293b",
                            borderRadius: "8px",
                            fontSize: "12px",
                          }}
                        />
                        {whatIf && (
                          <ReferenceLine
                            x={Math.round(whatIf.carbon_score / 10) * 10}
                            stroke="#06b6d4"
                            strokeDasharray="3 3"
                          />
                        )}
                        <Area
                          type="monotone"
                          dataKey="predicted_bp"
                          stroke="#10b981"
                          strokeWidth={2}
                          fill="url(#carbonGrad)"
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </Card>

                <Card className="lg:col-span-6">
                  <CardHeader
                    title="Linked Hyperledger Fabric Receipts"
                    subtitle={`Channel: greenfed · Bank partition: ${trace.bond.bank_id}`}
                  />
                  <div className="space-y-3 p-4 text-xs">
                    {[
                      {
                        label: "Phase 5 Bank Update Anchor",
                        rcpt: trace.ledger_receipts.phase5_bank_update_receipt,
                      },
                      {
                        label: "Phase 5 Reference Reading Anchor",
                        rcpt: trace.ledger_receipts.phase5_reading_receipt,
                      },
                      {
                        label: "Phase 5 Reference Explanation Anchor",
                        rcpt: trace.ledger_receipts.phase5_explanation_receipt,
                      },
                    ].map(({ label, rcpt }) => (
                      <div
                        key={label}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200/80 bg-slate-50/70 px-3 py-2 dark:border-slate-800 dark:bg-slate-900/60"
                      >
                        <div>
                          <div className="font-medium text-slate-800 dark:text-slate-200">
                            {label}
                          </div>
                          {rcpt ? (
                            <div className="mt-0.5 text-[11px] text-slate-500">
                              {rcpt.msp} · Block #{rcpt.block} · Code {rcpt.validationCode}
                            </div>
                          ) : (
                            <div className="text-[11px] text-slate-400">Unavailable</div>
                          )}
                        </div>
                        {rcpt && <HashPill label="Tx" value={rcpt.txid} chars={7} />}
                      </div>
                    ))}
                    {trace.ledger_receipts.phase6_round100_receipt && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/5 px-3 py-2">
                        <div>
                          <div className="flex items-center gap-1.5 font-medium text-emerald-700 dark:text-emerald-300">
                            <Cpu className="h-3.5 w-3.5" />
                            Phase 6 Round 100 Screen Verdict
                          </div>
                          <div className="mt-0.5 text-[11px] text-slate-500 dark:text-slate-400">
                            Block #{trace.ledger_receipts.phase6_round100_receipt.block} · Accepted{" "}
                            {trace.ledger_receipts.phase6_round100_receipt.accepted.length}/8 banks
                          </div>
                        </div>
                        <HashPill
                          label="Tx"
                          value={trace.ledger_receipts.phase6_round100_receipt.txid}
                          chars={7}
                        />
                      </div>
                    )}
                  </div>
                </Card>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

