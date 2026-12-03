export interface ModelOption {
  key: string;
  label: string;
  short_label: string;
}

export interface HealthResponse {
  status: string;
  models: ModelOption[];
  background_version: string;
  tolerance_bp: number;
}

export interface BondListItem {
  bond_id: string;
  project_id: string;
  bank_id: string;
  split: string;
  rating_tier: number;
  years_to_maturity: number;
  coupon_pct: number;
  carbon_score: number | null;
  controversies: number;
  spread_bp: number;
  reading_missing: boolean;
  reading_sha256: string | null;
}

export interface BondListResponse {
  total: number;
  reference_bond_id: string;
  items: BondListItem[];
}

export interface ShapContribution {
  feature: string;
  label: string;
  input_value: number;
  shap_bp: number;
  abs_shap_bp: number;
}

export interface WaterfallStep {
  step: string;
  feature: string;
  input_value?: number;
  start: number;
  end: number;
  delta: number;
  kind: "base" | "positive" | "negative" | "total";
}

export interface ShapExplanation {
  background_version: string;
  background_size: number;
  base_value_bp: number;
  predicted_bp: number;
  sum_contributions_bp: number;
  reconstructed_bp: number;
  additivity_error_bp: number;
  within_tolerance: boolean;
  tolerance_bp: number;
  contributions: ShapContribution[];
  waterfall: WaterfallStep[];
}

export interface CarbonSensitivityPoint {
  carbon_score: number;
  predicted_bp: number;
}

export interface FabricReceipt {
  bank: string;
  channel: string;
  commitment: string;
  kind: string;
  msp: string;
  txid: string;
  block: string;
  validationCode: number;
}

export interface BondTraceResponse {
  bond: {
    bond_id: string;
    project_id: string;
    bank_id: string;
    split: string;
    prediction_utc: string;
    benchmark_pct: number;
    bond_yield_pct: number;
    actual_spread_bp: number;
    predicted_spread_bp: number;
    prediction_error_bp: number;
    carbon_imputed: boolean;
    reading_age_minutes: number | null;
  };
  device: {
    device_id: string;
    registration: {
      project_id: string;
      public_key: string;
      calibration_id: string;
      valid_from: string;
      valid_until: string;
    } | null;
  };
  reading: {
    envelope: {
      payload: {
        schema: string;
        units: string;
        device_id: string;
        project_id: string;
        calibration_id: string;
        time_utc: string;
        sequence: number;
        energy_micro_kwh: number;
        emissions_micro_kg: number;
        intensity_nano: number;
      };
      signature: string;
      received_utc: string;
      verdict: string;
      reading_sha256: string;
    } | null;
    crypto_check: {
      signature_valid: boolean;
      digest_valid: boolean;
      computed_sha256?: string;
      verdict?: string;
      reason?: string;
    };
    baseline_kgco2e_per_kwh: number;
    project_event_count: number;
    rejected_events: Array<{
      sequence: number;
      time_utc: string;
      verdict: string;
      reading_sha256: string;
    }>;
  };
  model: {
    key: string;
    label: string;
    model_hash: string;
    round: number;
  };
  inputs: Record<string, number>;
  explanation: ShapExplanation;
  carbon_sensitivity: CarbonSensitivityPoint[];
  ledger_receipts: {
    phase5_reading_receipt: FabricReceipt | null;
    phase5_explanation_receipt: FabricReceipt | null;
    phase5_bank_update_receipt: FabricReceipt | null;
    phase5_reference_bond: string | null;
    phase6_round100_receipt: {
      accepted: string[];
      applied: boolean;
      next: string;
      round: number;
      run: string;
      submitted: number;
      txid: string;
      block: string;
    } | null;
  };
}

export interface ExplainResponse {
  model: {
    key: string;
    label: string;
    model_hash: string;
    round: number;
  };
  inputs: Record<string, number>;
  explanation: ShapExplanation;
  carbon_sensitivity: CarbonSensitivityPoint[];
}

export interface BenchmarksResponse {
  phase3_by_effect: Record<
    string,
    {
      effect: number;
      training_mean_bp: number;
      imputed_counts: Record<string, number>;
      rows: Array<{
        model: string;
        features: string;
        rmse_bp: number;
        mae_bp: number;
        mape_pct: number | null;
        count: number;
      }>;
      per_bank: Array<{
        model: string;
        features: string;
        bank: string;
        rmse_bp: number;
        mae_bp: number;
        mape_pct: number | null;
        count: number;
      }>;
    }
  >;
  phase4: Array<{
    layout: string;
    policy: string;
    rounds: number;
    rmse_bp: number;
    mae_bp: number;
    mape_pct: number;
    count: number;
    model_sha256: string;
  }>;
  phase4_per_bank: Array<{
    bank: string;
    rmse_bp: number;
    mae_bp: number;
    mape_pct: number;
    count: number;
  }>;
  phase6: Array<{
    noisy_banks: number;
    policy: string;
    threshold: number | null;
    ledger: boolean;
    rmse_bp: number;
    mae_bp: number;
    mape_pct: number;
    clean_rejected: number;
    noisy_rejected: number;
    skipped: number;
    training_seconds: number;
    model_hash: string;
  }>;
  phase2_oracle: Record<
    string,
    {
      verdicts: Record<string, number>;
      bonds_total: number;
      bonds_missing: number;
      bonds_using_earlier_reading: number;
      bias_evaluation: {
        unbiased: { devices: number; accepted: number; submitted: number; accepted_mean_observed_minus_clean_points: number };
        biased: { devices: number; accepted: number; submitted: number; accepted_mean_observed_minus_clean_points: number };
      };
    }
  >;
  global_shap: {
    model_key: string;
    model_hash: string;
    background_version: string;
    sample_size: number;
    features: Array<{
      feature: string;
      label: string;
      mean_abs_shap_bp: number;
      mean_signed_shap_bp: number;
    }>;
  };
  phase8_5seed?: {
    seeds: number[];
    model_summary: Record<
      string,
      {
        rmse_bp: { mean: number; sd: number };
        mae_bp: { mean: number; sd: number };
        mape_pct: { mean: number; sd: number };
      }
    >;
    shap_summary: {
      carbon_20_to_80_delta_bp: { mean: number; sd: number };
    };
    ledger_overhead: {
      payload_bytes: {
        digest_sha256_bytes: number;
        canonical_reading_bytes: number;
        phase6_round_verdict_mean_bytes: number;
      };
      latency_and_throughput: {
        local_100_rounds_seconds: number;
        fabric_100_rounds_seconds: number;
        mean_ledger_commit_overhead_ms_per_round: number;
        round_commit_throughput_tx_per_sec: number;
      };
      storage: {
        fabric_network_total: { bytes: number; files: number };
      };
    };
  } | null;
}

export interface ScreeningExperiment {
  key: string;
  summary: {
    noisy_banks: number;
    policy: string;
    threshold: number | null;
    ledger: boolean;
    rmse_bp: number;
    mae_bp: number;
    mape_pct: number;
    clean_submitted: number;
    noisy_submitted: number;
    clean_rejected: number;
    noisy_rejected: number;
    skipped: number;
    model_hash: string;
    training_seconds: number;
    noisy_bank_ids: string[];
  };
  bank_summary: Array<{
    bank: string;
    noisy: boolean;
    accepted: number;
    rejected: number;
    mean_norm: number;
    max_norm: number;
    min_norm: number;
  }>;
  rounds: Array<{
    round: number;
    submitted: number;
    accepted: number;
    missing: number;
    applied: boolean;
    model_hash: string;
    banks: Record<
      string,
      {
        reason: string;
        norm: number | null;
        noisy: boolean;
        arrival_ms: number;
      }
    >;
  }>;
}

export interface ScreeningResponse {
  run_folder: string;
  calibration: {
    quantile: number;
    threshold: number;
    sample_count: number;
    min_norm: number;
    max_norm: number;
  };
  contract_checks: {
    rejected: string[];
    quorum_receipt: {
      accepted: string[];
      applied: boolean;
      submitted: number;
      txid: string;
      block: string;
    };
    missing_banks: string[];
    skipped: boolean;
  };
  comparison: Array<{
    key: string;
    noisy_banks: number;
    policy: string;
    threshold: number | null;
    ledger: boolean;
    rmse_bp: number;
    mae_bp: number;
    mape_pct: number;
    clean_submitted: number;
    noisy_submitted: number;
    clean_rejected: number;
    noisy_rejected: number;
    skipped: number;
    training_seconds: number;
    model_hash: string;
  }>;
  experiments: Record<string, ScreeningExperiment>;
}

export interface AuditResponse {
  phase5_run: string;
  phase6_run: string;
  verification: {
    fabric: string;
    channel: string;
    commitmentsVerified: number;
    peerOrganizations: string[];
    originalMatches: boolean;
    alteredCopyMatches: boolean;
    readingTxId: string;
    readingBlock: string;
    banks: number;
  };
  endorsement_checks: {
    rejected: string[];
  };
  registrations: Array<{
    bank: string;
    msp: string;
    txid: string;
    block: string;
  }>;
  evidence_records: Array<
    FabricReceipt & {
      salt: string | null;
      record: unknown;
      recomputed_commitment: string | null;
      verified: boolean;
    }
  >;
  altered_reading_example: unknown;
  phase6_contract_checks: ScreeningResponse["contract_checks"];
  phase6_fabric_rounds: Array<{
    round: number;
    source: string;
    next: string;
    txid: string | null;
    block: string | null;
    accepted: string[];
    applied: boolean;
    submitted: number;
    signature: string;
  }>;
}

export interface TamperVerifyResponse {
  commitment: string;
  bank: string;
  kind: string;
  anchored_commitment: string;
  recomputed_commitment: string;
  matches: boolean;
  original_bytes: number;
  candidate_bytes: number;
}

