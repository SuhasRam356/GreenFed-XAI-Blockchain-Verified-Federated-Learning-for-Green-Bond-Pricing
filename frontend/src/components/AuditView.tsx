import React from "react";
import {
  AlertOctagon,
  Blocks,
  CheckCircle2,
  FileWarning,
  Lock,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";
import { api } from "../api";
import type { AuditResponse, TamperVerifyResponse } from "../types";
import { Badge, Card, CardHeader, HashPill, StatTile, cn } from "./ui";

export function AuditView() {
  const [data, setData] = React.useState<AuditResponse | null>(null);
  const [selectedCommitment, setSelectedCommitment] = React.useState<string>("");
  const [editorText, setEditorText] = React.useState("");
  const [parseError, setParseError] = React.useState<string | null>(null);
  const [verifyResult, setVerifyResult] = React.useState<TamperVerifyResponse | null>(null);
  const [roundFilter, setRoundFilter] = React.useState("");

  React.useEffect(() => {
    api
      .audit()
      .then((res) => {
        setData(res);
        const reading =
          res.evidence_records.find((r) => r.kind === "reading") ?? res.evidence_records[0];
        if (reading) {
          setSelectedCommitment(reading.commitment);
          setEditorText(JSON.stringify(reading.record, null, 2));
        }
      })
      .catch(console.error);
  }, []);

  if (!data) {
    return (
      <Card className="flex h-64 items-center justify-center text-sm text-slate-400">
        Loading Hyperledger Fabric 2.5.16 evidence &amp; commitments...
      </Card>
    );
  }

  const activeEvidence = data.evidence_records.find(
    (r) => r.commitment === selectedCommitment
  );

  const selectRecord = (commitment: string) => {
    const rec = data.evidence_records.find((r) => r.commitment === commitment);
    if (!rec) return;
    setSelectedCommitment(rec.commitment);
    setEditorText(JSON.stringify(rec.record, null, 2));
    setParseError(null);
    setVerifyResult(null);
  };

  const handleVerify = async () => {
    if (!activeEvidence) return;
    try {
      const parsed = JSON.parse(editorText);
      setParseError(null);
      const res = await api.verifyTamper(activeEvidence.commitment, parsed);
      setVerifyResult(res);
    } catch (e) {
      setParseError((e as Error).message);
    }
  };

  const handleSimulateTamper = async () => {
    if (!activeEvidence) return;
    try {
      const parsed = JSON.parse(editorText);
      if (parsed?.payload?.energy_micro_kwh !== undefined) {
        parsed.payload.energy_micro_kwh += 1;
      } else if (parsed?.predicted_bp !== undefined) {
        parsed.predicted_bp = Number((parsed.predicted_bp + 0.5).toFixed(4));
      } else if (parsed?.sample_count !== undefined) {
        parsed.sample_count += 1;
      } else if (parsed?.device_id !== undefined) {
        parsed.device_id = `${parsed.device_id}-TAMPERED`;
      } else {
        parsed._tampered = true;
      }
      const nextText = JSON.stringify(parsed, null, 2);
      setEditorText(nextText);
      setParseError(null);
      const res = await api.verifyTamper(activeEvidence.commitment, parsed);
      setVerifyResult(res);
    } catch (e) {
      setParseError((e as Error).message);
    }
  };

  const filteredRounds = data.phase6_fabric_rounds.filter((r) => {
    if (!roundFilter.trim()) return true;
    const q = roundFilter.trim().toLowerCase();
    return (
      String(r.round).includes(q) ||
      (r.txid ?? "").toLowerCase().includes(q) ||
      String(r.block ?? "").includes(q)
    );
  });

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-white">
            Hyperledger Fabric Audit &amp; Tamper Verifier
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Verify salted SHA-256 commitments (`greenfed/receipt/v1`), Org1MSP + Org2MSP endorsements, and 100 on-chain screening verdicts.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="emerald">Fabric {data.verification.fabric}</Badge>
          <Badge variant="cyan">Channel: {data.verification.channel}</Badge>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile
          label="Anchored Commitments"
          value={`${data.verification.commitmentsVerified} / 11`}
          hint={data.verification.peerOrganizations.join(" + ")}
          accent="emerald"
          icon={<ShieldCheck className="h-4 w-4" />}
        />
        <StatTile
          label="Original vs Altered Check"
          value={
            data.verification.originalMatches && !data.verification.alteredCopyMatches
              ? "Tamper Detected"
              : "Check"
          }
          hint={`Original: true · Altered: ${String(data.verification.alteredCopyMatches)}`}
          accent="cyan"
          icon={<Lock className="h-4 w-4" />}
        />
        <StatTile
          label="Phase 6 On-Chain Rounds"
          value={data.phase6_fabric_rounds.length}
          hint="Screen chaincode commits (2 noisy banks)"
          icon={<Blocks className="h-4 w-4" />}
        />
        <StatTile
          label="Rejected Attack Probes"
          value={
            data.endorsement_checks.rejected.length +
            data.phase6_contract_checks.rejected.length
          }
          hint="Endorsement + screen negative contract tests"
          accent="amber"
          icon={<FileWarning className="h-4 w-4" />}
        />
      </div>

      {/* Interactive Salted Commitment Verifier */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader
            title="Phase 5 Anchored Private Evidence (11)"
            subtitle={`Run ${data.phase5_run}`}
          />
          <div className="max-h-[430px] divide-y divide-slate-100 overflow-y-auto dark:divide-slate-800/70">
            {data.evidence_records.map((rec) => {
              const active = rec.commitment === selectedCommitment;
              return (
                <button
                  key={rec.commitment}
                  type="button"
                  onClick={() => selectRecord(rec.commitment)}
                  className={cn(
                    "flex w-full items-center justify-between px-4 py-2.5 text-left transition",
                    active
                      ? "bg-emerald-500/10 dark:bg-emerald-500/15"
                      : "hover:bg-slate-50 dark:hover:bg-slate-800/40"
                  )}
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold capitalize text-slate-900 dark:text-slate-100">
                        {rec.kind}
                      </span>
                      <Badge variant="neutral">{rec.bank}</Badge>
                      <Badge variant="cyan">{rec.msp}</Badge>
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-slate-500">
                      Block #{rec.block} · {rec.commitment.slice(0, 14)}…
                    </div>
                  </div>
                  {rec.verified ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" />
                  ) : (
                    <AlertOctagon className="h-4 w-4 shrink-0 text-rose-500" />
                  )}
                </button>
              );
            })}
          </div>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="Live Commitment &amp; Tamper Simulator"
            subtitle="Edit any field below and recompute SHA-256(greenfed/receipt/v1 || bank || kind || salt || canonical_json)"
            action={
              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  onClick={handleSimulateTamper}
                  className="rounded-md border border-rose-500/40 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-600 hover:bg-rose-500/20 dark:text-rose-300"
                >
                  Simulate Tamper
                </button>
                <button
                  type="button"
                  onClick={() => activeEvidence && selectRecord(activeEvidence.commitment)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-[11px] hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
                >
                  <RotateCcw className="h-3 w-3" /> Reset
                </button>
                <button
                  type="button"
                  onClick={handleVerify}
                  className="rounded-md bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
                >
                  Verify Commitment
                </button>
              </div>
            }
          />
          <div className="space-y-3 p-4">
            {activeEvidence && (
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <HashPill label="Anchored" value={activeEvidence.commitment} chars={10} />
                <HashPill label="TxID" value={activeEvidence.txid} chars={10} />
              </div>
            )}

            <textarea
              value={editorText}
              onChange={(e) => setEditorText(e.target.value)}
              rows={12}
              spellCheck={false}
              className="w-full rounded-lg border border-slate-200 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-emerald-200 outline-none focus:border-emerald-500 dark:border-slate-800"
            />

            {parseError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-400">
                Invalid JSON: {parseError}
              </div>
            )}

            {verifyResult && (
              <div
                className={cn(
                  "rounded-lg border p-3 text-xs",
                  verifyResult.matches
                    ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                    : "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                )}
              >
                <div className="flex items-center gap-2 font-semibold">
                  {verifyResult.matches ? (
                    <>
                      <CheckCircle2 className="h-4 w-4" />
                      COMMITMENT VERIFIED — Record matches Fabric ledger state
                    </>
                  ) : (
                    <>
                      <AlertOctagon className="h-4 w-4" />
                      TAMPER DETECTED — Recomputed commitment does not match Fabric ledger!
                    </>
                  )}
                </div>
                <div className="mt-2 space-y-1 font-mono text-[11px]">
                  <div>Anchored:   {verifyResult.anchored_commitment}</div>
                  <div>Recomputed: {verifyResult.recomputed_commitment}</div>
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>

      {/* Negative Contract Security Tests + Bank Registrations */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader
            title="Smart Contract Security Enforcement"
            subtitle="Live chaincode negative tests verified against running peers"
          />
          <div className="space-y-4 p-4 text-xs">
            <div>
              <div className="mb-2 font-semibold text-slate-700 dark:text-slate-200">
                Phase 5 Oracle Chaincode Rejections
              </div>
              <div className="flex flex-wrap gap-1.5">
                {data.endorsement_checks.rejected.map((r) => (
                  <Badge key={r} variant="emerald">
                    ✓ Rejected: {r}
                  </Badge>
                ))}
              </div>
            </div>
            <div>
              <div className="mb-2 font-semibold text-slate-700 dark:text-slate-200">
                Phase 6 Screen Chaincode Rejections &amp; Quorum Guard
              </div>
              <div className="flex flex-wrap gap-1.5">
                {data.phase6_contract_checks.rejected.map((r) => (
                  <Badge key={r} variant="emerald">
                    ✓ Rejected: {r}
                  </Badge>
                ))}
                {data.phase6_contract_checks.skipped && (
                  <Badge variant="amber">
                    ✓ Skipped quorum-fail round (4/6 accepted &lt; 5)
                  </Badge>
                )}
              </div>
            </div>
            <div>
              <div className="mb-2 font-semibold text-slate-700 dark:text-slate-200">
                Enrolled Virtual Banks (MSP Mapping)
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {data.registrations.map((reg) => (
                  <div
                    key={reg.bank}
                    className="flex items-center justify-between rounded-md border border-slate-200/80 px-2.5 py-1.5 font-mono text-[11px] dark:border-slate-800"
                  >
                    <span>{reg.bank}</span>
                    <span className="text-slate-400">
                      {reg.msp} · #{reg.block}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader
            title="Phase 6 Fabric Screen Ledger Explorer (100 Rounds)"
            subtitle="Committed round verdicts for 2-noisy-bank fixed cutoff (τ=2.5)"
            action={
              <input
                value={roundFilter}
                onChange={(e) => setRoundFilter(e.target.value)}
                placeholder="Filter round, block, txid..."
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs outline-none focus:border-emerald-500 dark:border-slate-700 dark:bg-slate-900"
              />
            }
          />
          <div className="max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 border-b border-slate-100 bg-slate-50 text-[11px] uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
                <tr>
                  <th className="px-3.5 py-2">Round</th>
                  <th className="px-3.5 py-2">Block</th>
                  <th className="px-3.5 py-2">Accepted</th>
                  <th className="px-3.5 py-2">TxID</th>
                  <th className="px-3.5 py-2">Next Model</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {filteredRounds.map((r) => (
                  <tr key={r.round} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="px-3.5 py-2 font-mono font-semibold">#{r.round}</td>
                    <td className="px-3.5 py-2 font-mono">{r.block ?? "—"}</td>
                    <td className="px-3.5 py-2">
                      <Badge variant={r.applied ? "emerald" : "rose"}>
                        {r.accepted.length}/{r.submitted} {r.applied ? "Applied" : "Skipped"}
                      </Badge>
                    </td>
                    <td className="px-3.5 py-2">
                      <HashPill value={r.txid} chars={6} />
                    </td>
                    <td className="px-3.5 py-2">
                      <HashPill value={r.next} chars={6} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </div>
  );
}

