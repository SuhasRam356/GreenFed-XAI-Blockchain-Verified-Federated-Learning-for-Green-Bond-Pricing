import React from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
} from "recharts";
import { Activity, CheckCircle2, Clock, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { ScreeningResponse } from "../types";
import { Badge, Card, CardHeader, StatTile, cn } from "./ui";

const BANK_COLORS: Record<string, string> = {
  Bank1: "#10b981",
  Bank2: "#06b6d4",
  Bank3: "#3b82f6",
  Bank4: "#f43f5e",
  Bank5: "#f97316",
  Bank6: "#8b5cf6",
  Bank7: "#14b8a6",
  Bank8: "#eab308",
};

export function ScreeningView() {
  const [data, setData] = React.useState<ScreeningResponse | null>(null);
  const [selectedKey, setSelectedKey] = React.useState("fabric-2-fixed");

  React.useEffect(() => {
    api.screening().then(setData).catch(console.error);
  }, []);

  if (!data) {
    return (
      <Card className="flex h-64 items-center justify-center text-sm text-slate-400">
        Loading 100-round federated screening telemetry...
      </Card>
    );
  }

  const exp = data.experiments[selectedKey] ?? Object.values(data.experiments)[0];
  const threshold = exp.summary.threshold;

  const roundNormSeries = exp.rounds.map((r) => {
    const row: Record<string, number | string> = {
      round: r.round,
      accepted: r.accepted,
    };
    for (const [bank, info] of Object.entries(r.banks)) {
      if (info.norm !== null) row[bank] = Number(info.norm.toFixed(4));
    }
    return row;
  });

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-white">
            Federated Update Screening &amp; Adversarial Resilience
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            100-round gradient norm verification across 8 banks (quorum &ge; 5 timely &amp; accepted, 60s cutoff). Run: <code className="font-mono">{data.run_folder}</code>
          </p>
        </div>
        <select
          value={selectedKey}
          onChange={(e) => setSelectedKey(e.target.value)}
          className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium dark:border-slate-700 dark:bg-slate-900"
        >
          {data.comparison.map((c) => (
            <option key={c.key} value={c.key}>
              {c.ledger ? "Fabric · " : "Local · "}
              {c.noisy_banks} Noisy · {c.policy}
              {c.threshold ? ` (τ=${c.threshold.toFixed(2)})` : ""}
            </option>
          ))}
        </select>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile
          label="Held-Out Test RMSE"
          value={`${exp.summary.rmse_bp.toFixed(2)} bp`}
          hint={`MAE ${exp.summary.mae_bp.toFixed(2)} bp · MAPE ${exp.summary.mape_pct.toFixed(2)}%`}
          accent={exp.summary.rmse_bp < 12 ? "emerald" : "rose"}
          icon={<Activity className="h-4 w-4" />}
        />
        <StatTile
          label="Noisy Updates Caught"
          value={`${exp.summary.noisy_rejected} / ${exp.summary.noisy_submitted}`}
          hint={
            exp.summary.noisy_bank_ids.length
              ? `Perturbed: ${exp.summary.noisy_bank_ids.join(", ")}`
              : "Clean baseline (0 noisy)"
          }
          accent={
            exp.summary.noisy_submitted === 0 || exp.summary.noisy_rejected === exp.summary.noisy_submitted
              ? "emerald"
              : "rose"
          }
          icon={<ShieldCheck className="h-4 w-4" />}
        />
        <StatTile
          label="False Positive Clean Rejects"
          value={`${exp.summary.clean_rejected} / ${exp.summary.clean_submitted}`}
          hint={`Skipped rounds: ${exp.summary.skipped} / 100`}
          accent={exp.summary.clean_rejected === 0 ? "cyan" : "amber"}
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <StatTile
          label="Execution + Ledger Latency"
          value={`${exp.summary.training_seconds.toFixed(2)} s`}
          hint={exp.summary.ledger ? "Includes 100 Fabric commit waits" : "In-memory Python/Flower"}
          icon={<Clock className="h-4 w-4" />}
        />
      </div>

      {/* Gradient Norm Timeline Chart */}
      <Card>
        <CardHeader
          title="Per-Round Euclidean Gradient Norms (Rounds 1–100)"
          subtitle={
            threshold !== null
              ? `Dashed line shows screening threshold τ = ${threshold.toFixed(4)} (Calibrated 99th pct = ${data.calibration.threshold.toFixed(4)})`
              : "Unscreened Plain FedAvg — all valid norms accepted regardless of magnitude"
          }
          action={
            <Badge variant={exp.summary.ledger ? "emerald" : "neutral"}>
              {exp.summary.ledger ? "Fabric Enforced" : "Local Screening"}
            </Badge>
          }
        />
        <div className="h-80 p-3">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={roundNormSeries} margin={{ top: 12, right: 24, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
              <XAxis dataKey="round" tick={{ fontSize: 11, fill: "#94a3b8" }} />
              <YAxis tick={{ fontSize: 11, fill: "#94a3b8" }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#090d14",
                  border: "1px solid #1e293b",
                  borderRadius: "8px",
                  fontSize: "11px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "11px" }} />
              {threshold !== null && (
                <ReferenceLine
                  y={threshold}
                  stroke="#f43f5e"
                  strokeDasharray="5 5"
                  label={{
                    value: `τ = ${threshold.toFixed(2)}`,
                    position: "insideTopRight",
                    fill: "#f43f5e",
                    fontSize: 11,
                  }}
                />
              )}
              {Object.keys(BANK_COLORS).map((b) => (
                <Line
                  key={b}
                  type="monotone"
                  dataKey={b}
                  stroke={BANK_COLORS[b]}
                  strokeWidth={exp.summary.noisy_bank_ids.includes(b) ? 2.4 : 1.3}
                  dot={false}
                  opacity={exp.summary.noisy_bank_ids.includes(b) ? 1 : 0.72}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Card>

      {/* Bank Matrix + Full 10-Experiment Table */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader
            title="8-Bank Screening Summary"
            subtitle="Per-bank gradient norm range and verdict counts across 100 rounds"
          />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5">Bank</th>
                  <th className="px-3.5 py-2.5">Role</th>
                  <th className="px-3.5 py-2.5 text-right">Mean Norm</th>
                  <th className="px-3.5 py-2.5 text-right">Accepted</th>
                  <th className="px-3.5 py-2.5 text-right">Rejected</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {exp.bank_summary.map((b) => (
                  <tr key={b.bank} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="px-3.5 py-2 font-mono font-semibold">{b.bank}</td>
                    <td className="px-3.5 py-2">
                      {b.noisy ? (
                        <Badge variant="rose">Noisy (+120 bp)</Badge>
                      ) : (
                        <Badge variant="emerald">Clean</Badge>
                      )}
                    </td>
                    <td className="px-3.5 py-2 text-right font-mono">{b.mean_norm.toFixed(3)}</td>
                    <td className="px-3.5 py-2 text-right font-mono text-emerald-600 dark:text-emerald-400">
                      {b.accepted}
                    </td>
                    <td
                      className={cn(
                        "px-3.5 py-2 text-right font-mono",
                        b.rejected > 0 ? "text-rose-600 dark:text-rose-400 font-semibold" : "text-slate-400"
                      )}
                    >
                      {b.rejected}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="Controlled Screening Matrix (All 10 Experiments)"
            subtitle="Identical seed, splits, initialization, and dropout schedules"
          />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
                <tr>
                  <th className="px-3.5 py-2.5">Treatment</th>
                  <th className="px-3.5 py-2.5 text-right">Noisy</th>
                  <th className="px-3.5 py-2.5 text-right">RMSE (bp)</th>
                  <th className="px-3.5 py-2.5 text-right">Noisy Rej.</th>
                  <th className="px-3.5 py-2.5 text-right">Clean Rej.</th>
                  <th className="px-3.5 py-2.5 text-right">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {data.comparison.map((c) => {
                  const active = c.key === selectedKey;
                  return (
                    <tr
                      key={c.key}
                      onClick={() => setSelectedKey(c.key)}
                      className={cn(
                        "cursor-pointer transition",
                        active
                          ? "bg-emerald-500/10 dark:bg-emerald-500/15"
                          : "hover:bg-slate-50/70 dark:hover:bg-slate-800/30"
                      )}
                    >
                      <td className="px-3.5 py-2 font-medium">
                        <div className="flex items-center gap-1.5">
                          <span className="capitalize">{c.policy}</span>
                          {c.ledger && <Badge variant="emerald">Fabric</Badge>}
                          {active && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />}
                        </div>
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono">{c.noisy_banks}</td>
                      <td
                        className={cn(
                          "px-3.5 py-2 text-right font-mono font-semibold",
                          c.rmse_bp > 12 ? "text-rose-500" : "text-emerald-600 dark:text-emerald-400"
                        )}
                      >
                        {c.rmse_bp.toFixed(2)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono">
                        {c.noisy_rejected}/{c.noisy_submitted}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono">
                        {c.clean_rejected}/{c.clean_submitted}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono text-slate-500">
                        {c.training_seconds.toFixed(1)}s
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}

