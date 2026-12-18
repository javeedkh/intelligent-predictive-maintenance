export type Machine = {
  machine_id: string;
  machine_name: string;
  machine_type: string;
  department: string;
  installation_date: string;
  operating_status: string;
  last_maintenance_date: string | null;
  current_risk_level: string;
  product_type: string;
  notes: string;
};

export type Prediction = {
  prediction_id: number;
  machine_id: string;
  predicted_at: string;
  air_temp_k: number;
  process_temp_k: number;
  rotational_speed_rpm: number;
  torque_nm: number;
  tool_wear_min: number;
  failure_probability: number;
  predicted_failure_class: number;
  risk_category: string;
  anomaly_status: string;
  anomaly_score: number;
  model_version: string;
  is_simulated: number;
  contributing_features?: Array<{
    feature: string;
    value: string;
    contribution: number;
    direction: string;
    method: string;
  }>;
  recommended_actions?: string[];
};

export type Reading = {
  reading_id: number;
  machine_id: string;
  recorded_at: string;
  air_temp_k: number;
  process_temp_k: number;
  rotational_speed_rpm: number;
  torque_nm: number;
  tool_wear_min: number;
  vibration_mm_s: number | null;
  pressure_bar: number | null;
  voltage_v: number | null;
  operating_state: string;
};

export type MaintenanceRecord = {
  record_id: number;
  machine_id: string;
  maintenance_type: string;
  description: string;
  performed_by: string;
  maintenance_date: string;
  outcome: string;
  cost_estimate: number;
};

export type Alert = {
  alert_id: number;
  machine_id: string;
  alert_type: string;
  severity: string;
  triggering_sensor_info: string;
  predicted_failure_risk: number | null;
  suggested_action: string;
  status: string;
  created_at: string;
};

export type ModelSummary = {
  model_name: string;
  model_version: string;
  trained_at: string;
  metrics: Record<string, unknown> & {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1_score?: number;
    roc_auc?: number;
    pr_auc?: number;
    confusion_matrix?: number[][];
    roc_curve?: { fpr: number[]; tpr: number[] };
    pr_curve?: { precision: number[]; recall: number[] };
  };
  model_comparison: Record<string, Record<string, number>>;
  feature_importances: Array<{ feature: string; importance: number }>;
  feature_names: string[];
  is_calibrated: boolean;
  selection_rationale: string;
  training_records: number;
  testing_records: number;
};

export type DashboardData = {
  machines: Machine[];
  predictions: Prediction[];
  readings: Reading[];
  alerts: Alert[];
  maintenance: MaintenanceRecord[];
  kpis: {
    total_machines: number;
    healthy_machines: number;
    attention_machines: number;
    high_risk_machines: number;
    critical_risk_machines: number;
    total_predictions: number;
    active_alerts: number;
    anomalies_detected: number;
  };
  latest_risk_by_machine: Prediction[];
  active_model: ModelSummary | null;
  recent_alerts: Alert[];
};

export type AppConfig = {
  app_title: string;
  app_subtitle: string;
  machine_types: string[];
  departments: string[];
  operating_statuses: string[];
  product_types: string[];
  simulation_profiles: string[];
  risk_thresholds: { low_max: number; moderate_max: number; high_max: number };
  sensor_limits: Record<string, number>;
};

export async function apiRequest<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  if (!(init.body instanceof FormData) && init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`/api/${path.replace(/^\/+/, "")}`, {
    ...init,
    headers,
    cache: "no-store",
  });
  const payload: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const detail =
      typeof payload === "object" && payload !== null && "detail" in payload
        ? String((payload as { detail: unknown }).detail)
        : `Request failed (${response.status})`;
    throw new Error(detail);
  }

  return payload as T;
}

export function jsonBody(value: unknown): string {
  return JSON.stringify(value);
}

export function downloadCsv(filename: string, rows: Record<string, unknown>[]) {
  if (rows.length === 0) return;
  const columns = Object.keys(rows[0]);
  const escape = (value: unknown) =>
    `"${String(value ?? "").replaceAll('"', '""')}"`;
  const csv = [
    columns.map(escape).join(","),
    ...rows.map((row) => columns.map((column) => escape(row[column])).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

export function celsiusFromKelvin(value: number): number {
  return value - 273.15;
}

export function formatPercent(value: number | undefined): string {
  return value === undefined ? "—" : `${(value * 100).toFixed(1)}%`;
}
