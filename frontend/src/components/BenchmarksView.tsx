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
  Legend,
} from "recharts";
import { BarChart3, Layers, ShieldAlert, Sparkles } from "lucide-react";
import { api } from "../api";
import type { BenchmarksResponse } from "../types";
import { Badge, Card, CardHeader, StatTile } from "./ui";

export function BenchmarksView() {
  const [data, setData] = React.useState<BenchmarksResponse | null>(null);
  const [effect, setEffect] = React.useState("-0.8");
  const [metric, setMetric] = React.useState<"rmse_bp" | "mae_bp" | "mape_pct">("rmse_bp");
  const [featureSet, setFeatureSet] = React.useState("all_five");

  React.useEffect(() => {
    api.benchmarks().then(setData).catch(console.error);
  }, []);

  if (!data) {
    return (
      <Card className="flex h-64 items-center justify-center text-sm text-slate-400">
        Loading cross-phase benchmarks &amp; global SHAP importances...
      </Card>
    );
  }

  const effectBlock = data.phase3_by_effect[effect] ?? Object.values(data.phase3_by_effect)[0];
  const oracleBlock = data.phase2_oracle[effect] ?? Object.values(data.phase2_oracle)[0];

  // Unified paper model comparison on effect = -0.8 (or selected effect for Phase 3 baselines)
  const phase3Subset = effectBlock.rows.filter(
    (r) => r.features === featureSet || r.model === "training_mean"
  );

  const modelLabels: Record<string, string> = {
    training_mean: "Training Mean",
    linear: "Linear Regression",
    xgboost: "XGBoost",
    pytorch: "Centralized MLP",
  };

  const unifiedRows = phase3Subset.map((r) => ({
    name: modelLabels[r.model] ?? r.model,
    rmse_bp: r.rmse_bp,
    mae_bp: r.mae_bp,
    mape_pct: r.mape_pct ?? 0,
    group: "Centralized Baseline",
  }));

  if (effect === "-0.8") {
    const p4Sample = data.phase4.find((x) => x.layout === "balanced" && x.policy === "sample");
    const p4Equal = data.phase4.find((x) => x.layout === "balanced" && x.policy === "equal");
    const p6Plain = data.phase6.find((x) => x.noisy_banks === 2 && x.policy === "plain");
    const p6Fabric = data.phase6.find((x) => x.noisy_banks === 2 && x.ledger);

    if (p4Equal)
      unifiedRows.push({
        name: "FedAvg (Equal)",
        rmse_bp: p4Equal.rmse_bp,
        mae_bp: p4Equal.mae_bp,
        mape_pct: p4Equal.mape_pct,
        group: "Federated (Clean)",
      });
    if (p4Sample)
      unifiedRows.push({
        name: "FedAvg (Sample)",
        rmse_bp: p4Sample.rmse_bp,
        mae_bp: p4Sample.mae_bp,
        mape_pct: p4Sample.mape_pct,
        group: "Federated (Clean)",
      });
    if (p6Plain)
      unifiedRows.push({
        name: "Plain FedAvg (2 Noisy)",
        rmse_bp: p6Plain.rmse_bp,
        mae_bp: p6Plain.mae_bp,
        mape_pct: p6Plain.mape_pct,
        group: "Adversarial",
      });
    if (p6Fabric)
      unifiedRows.push({
        name: "GreenFed-XAI + Fabric",
        rmse_bp: p6Fabric.rmse_bp,
        mae_bp: p6Fabric.mae_bp,
        mape_pct: p6Fabric.mape_pct,
        group: "Screened + Ledger",
      });
  }

  // Financial vs +Carbon delta
  const finOnly = effectBlock.rows.filter((r) => r.features === "financial");
  const finCarbon = effectBlock.rows.filter((r) => r.features === "financial_carbon");
  const deltaData = ["linear", "xgboost", "pytorch"].map((m) => {
    const a = finOnly.find((r) => r.model === m);
    const b = finCarbon.find((r) => r.model === m);
    return {
      model: modelLabels[m],
      financial_only: a?.[metric] ?? 0,
      plus_carbon: b?.[metric] ?? 0,
    };
  });

  const metricLabel =
    metric === "rmse_bp" ? "RMSE (bp)" : metric === "mae_bp" ? "MAE (bp)" : "MAPE (%)";

  const bestModel = [...unifiedRows].sort((a, b) => a.rmse_bp - b.rmse_bp)[0];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-white">
            Model &amp; Portfolio Benchmarks
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Controlled evaluation across 1,500 held-out test bonds comparing centralized baselines, Flower FedAvg, and Fabric-screened GreenFed-XAI.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={effect}
            onChange={(e) => setEffect(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="-0.8">Carbon Effect: -0.8 bp/pt (Default)</option>
            <option value="-0.3">Carbon Effect: -0.3 bp/pt (Weak)</option>
            <option value="0.0">Carbon Effect: 0.0 bp/pt (Zero)</option>
          </select>
          <select
            value={featureSet}
            onChange={(e) => setFeatureSet(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="all_five">All 5 Features</option>
            <option value="financial_carbon">Financial + Carbon</option>
            <option value="financial_controversies">Financial + Controversies</option>
            <option value="financial">Financial Only</option>
          </select>
          <select
            value={metric}
            onChange={(e) => setMetric(e.target.value as typeof metric)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="rmse_bp">Metric: RMSE (bp)</option>
            <option value="mae_bp">Metric: MAE (bp)</option>
            <option value="mape_pct">Metric: MAPE (%)</option>
          </select>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile
          label="Lowest Held-Out RMSE"
          value={`${bestModel.rmse_bp.toFixed(2)} bp`}
          hint={bestModel.name}
          accent="emerald"
          icon={<BarChart3 className="h-4 w-4" />}
        />
        <StatTile
          label="Oracle Readings Accepted"
          value={(oracleBlock?.verdicts?.accepted ?? 0).toLocaleString()}
          hint={`${oracleBlock?.verdicts?.sudden_jump ?? 0} sudden_jump rejected · ${oracleBlock?.bonds_missing ?? 0} missing`}
          accent="cyan"
          icon={<Layers className="h-4 w-4" />}
        />
        <StatTile
          label="Biased Sensor Survivorship"
          value={`${(oracleBlock?.bias_evaluation?.biased?.accepted_mean_observed_minus_clean_points ?? 0).toFixed(2)} pts`}
          hint={`${oracleBlock?.bias_evaluation?.biased?.devices ?? 25} steady-biased devices (trusted boundary)`}
          accent="amber"
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <StatTile
          label="Global Top SHAP Driver"
          value={data.global_shap.features[0]?.label ?? "—"}
          hint={`Mean |SHAP| = ${data.global_shap.features[0]?.mean_abs_shap_bp.toFixed(2)} bp (n=${data.global_shap.sample_size})`}
          icon={<Sparkles className="h-4 w-4" />}
        />
      </div>

      {/* Main Comparison + Global SHAP */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader
            title={`Held-Out Test Comparison — ${metricLabel}`}
            subtitle={
              effect === "-0.8"
                ? "Includes Phase 4 FedAvg & Phase 6 2-noisy-bank runs (all evaluated on identical 1,500 test bonds)"
                : "Phase 3 centralized baselines for selected carbon effect"
            }
          />
          <div className="h-80 p-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={unifiedRows} margin={{ top: 10, right: 20, left: 4, bottom: 38 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                <XAxis
                  dataKey="name"
                  angle={-20}
                  textAnchor="end"
                  interval={0}
                  height={56}
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                />
                <YAxis tick={{ fontSize: 11, fill: "#94a3b8" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#090d14",
                    border: "1px solid #1e293b",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey={metric} radius={[6, 6, 0, 0]}>
                  {unifiedRows.map((entry, idx) => {
                    let fill = "#64748b";
                    if (entry.group === "Federated (Clean)") fill = "#06b6d4";
                    if (entry.group === "Adversarial") fill = "#f43f5e";
                    if (entry.group === "Screened + Ledger") fill = "#10b981";
                    if (entry.name === "Centralized MLP") fill = "#3b82f6";
                    return <Cell key={idx} fill={fill} />;
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader
            title="Global Mean |SHAP| Importance"
            subtitle={`Actual final federated model (GreenFed-XAI + Fabric, n=${data.global_shap.sample_size} test bonds)`}
          />
          <div className="h-80 p-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.global_shap.features}
                layout="vertical"
                margin={{ top: 10, right: 24, left: 16, bottom: 10 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                <XAxis type="number" unit=" bp" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={130}
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#090d14",
                    border: "1px solid #1e293b",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="mean_abs_shap_bp" name="Mean |SHAP| (bp)" fill="#10b981" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Incremental Value of Carbon + Per-Bank Portfolio Breakdown */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader
            title="Incremental Value of Verified Carbon"
            subtitle={`Financial features alone vs. Financial + Carbon (${metricLabel})`}
          />
          <div className="h-64 p-3">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={deltaData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                <XAxis dataKey="model" tick={{ fontSize: 11, fill: "#94a3b8" }} />
                <YAxis tick={{ fontSize: 11, fill: "#94a3b8" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#090d14",
                    border: "1px solid #1e293b",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="financial_only" name="Financial Only" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="plus_carbon" name="Financial + Carbon" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="Per-Bank Portfolio Held-Out Performance"
            subtitle="Eight virtual banks (Phase 4 Balanced Sample-Weighted, Round 100)"
          />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Bank</th>
                  <th className="px-4 py-2.5 text-right">Test Bonds</th>
                  <th className="px-4 py-2.5 text-right">RMSE (bp)</th>
                  <th className="px-4 py-2.5 text-right">MAE (bp)</th>
                  <th className="px-4 py-2.5 text-right">MAPE (%)</th>
                  <th className="px-4 py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {data.phase4_per_bank.map((b) => (
                  <tr key={b.bank} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="px-4 py-2 font-mono font-semibold text-slate-900 dark:text-slate-100">
                      {b.bank}
                    </td>
                    <td className="px-4 py-2 text-right font-mono">{b.count}</td>
                    <td className="px-4 py-2 text-right font-mono text-emerald-600 dark:text-emerald-400">
                      {b.rmse_bp.toFixed(2)}
                    </td>
                    <td className="px-4 py-2 text-right font-mono">{b.mae_bp.toFixed(2)}</td>
                    <td className="px-4 py-2 text-right font-mono">{b.mape_pct.toFixed(2)}%</td>
                    <td className="px-4 py-2">
                      <Badge variant="emerald">Balanced</Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {/* Phase 8 Five-Seed Reproducibility & Fabric Overhead */}
      {data.phase8_5seed && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <Card className="lg:col-span-7">
            <CardHeader
              title={`5-Seed Reproducibility Summary (Seeds: ${data.phase8_5seed.seeds.join(", ")})`}
              subtitle={`Mean ± SD across 5 independent paper-size runs · Counterfactual Carbon 20→80 shift: ${data.phase8_5seed.shap_summary.carbon_20_to_80_delta_bp.mean.toFixed(2)} ± ${data.phase8_5seed.shap_summary.carbon_20_to_80_delta_bp.sd.toFixed(2)} bp`}
            />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
                  <tr>
                    <th className="px-4 py-2">Model</th>
                    <th className="px-4 py-2 text-right">RMSE (bp) Mean ± SD</th>
                    <th className="px-4 py-2 text-right">MAE (bp) Mean ± SD</th>
                    <th className="px-4 py-2 text-right">MAPE (%) Mean ± SD</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {[
                    ["linear", "Linear Regression (OLS)"],
                    ["xgboost", "XGBoost"],
                    ["centralized_pytorch", "Centralized MLP"],
                    ["fedavg_sample", "FedAvg (Sample, Clean)"],
                    ["plain_fedavg_2noisy", "Plain FedAvg (2 Noisy)"],
                    ["greenfed_xai_fixed_2noisy", "GreenFed-XAI Fixed τ=2.5 (2 Noisy)"],
                    ["greenfed_xai_calibrated_2noisy", "GreenFed-XAI Calibrated (2 Noisy)"],
                  ]
                    .filter(([k]) => data.phase8_5seed?.model_summary[k])
                    .map(([k, label]) => {
                      const s = data.phase8_5seed!.model_summary[k];
                      return (
                        <tr key={k} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                          <td className="px-4 py-2 font-medium text-slate-900 dark:text-slate-100">
                            {label}
                          </td>
                          <td className="px-4 py-2 text-right font-mono">
                            {s.rmse_bp.mean.toFixed(2)} ± {s.rmse_bp.sd.toFixed(2)}
                          </td>
                          <td className="px-4 py-2 text-right font-mono">
                            {s.mae_bp.mean.toFixed(2)} ± {s.mae_bp.sd.toFixed(2)}
                          </td>
                          <td className="px-4 py-2 text-right font-mono">
                            {s.mape_pct.mean.toFixed(2)} ± {s.mape_pct.sd.toFixed(2)}%
                          </td>
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>
          </Card>

          <Card className="lg:col-span-5">
            <CardHeader
              title="Measured Fabric Ledger Overhead"
              subtitle="Phase 5 & Phase 6 real commit latency and storage footprint"
            />
            <div className="space-y-2.5 p-4 text-xs">
              {[
                [
                  "100-Round Runtime (Local vs Fabric)",
                  `${data.phase8_5seed.ledger_overhead.latency_and_throughput.local_100_rounds_seconds.toFixed(2)}s vs ${data.phase8_5seed.ledger_overhead.latency_and_throughput.fabric_100_rounds_seconds.toFixed(2)}s`,
                ],
                [
                  "Mean Commit Overhead / Round",
                  `${data.phase8_5seed.ledger_overhead.latency_and_throughput.mean_ledger_commit_overhead_ms_per_round.toFixed(1)} ms (${data.phase8_5seed.ledger_overhead.latency_and_throughput.round_commit_throughput_tx_per_sec.toFixed(2)} tx/s)`,
                ],
                [
                  "On-Chain Digest vs Canonical Reading",
                  `${data.phase8_5seed.ledger_overhead.payload_bytes.digest_sha256_bytes} B digest vs ${data.phase8_5seed.ledger_overhead.payload_bytes.canonical_reading_bytes} B JSON`,
                ],
                [
                  "Phase 6 Signed Round Verdict (Mean)",
                  `${(data.phase8_5seed.ledger_overhead.payload_bytes.phase6_round_verdict_mean_bytes / 1024).toFixed(2)} KB`,
                ],
                [
                  "Persisted Fabric Network State",
                  `${(data.phase8_5seed.ledger_overhead.storage.fabric_network_total.bytes / (1024 * 1024)).toFixed(2)} MiB (${data.phase8_5seed.ledger_overhead.storage.fabric_network_total.files} files)`,
                ],
              ].map(([k, v]) => (
                <div
                  key={k}
                  className="flex items-center justify-between gap-2 rounded-lg border border-slate-200/80 bg-slate-50/70 px-3 py-2 dark:border-slate-800 dark:bg-slate-900/60"
                >
                  <span className="text-slate-600 dark:text-slate-300">{k}</span>
                  <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                    {v}
                  </span>
                </div>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}

