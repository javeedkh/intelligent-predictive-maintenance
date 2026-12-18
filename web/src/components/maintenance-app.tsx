"use client";

import {
  Activity,
  BarChart3,
  BellRing,
  Boxes,
  Cpu,
  Database,
  History,
  LayoutDashboard,
  LoaderCircle,
  Play,
  Pause,
  Plus,
  RefreshCw,
  Settings,
  ShieldAlert,
  Trash2,
  Wrench,
  Zap,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  apiRequest,
  celsiusFromKelvin,
  downloadCsv,
  formatPercent,
  jsonBody,
  type Alert,
  type AppConfig,
  type DashboardData,
  type Machine,
  type MaintenanceRecord,
  type ModelSummary,
  type Prediction,
  type Reading,
} from "@/lib/api";

const navigation = [
  { id: "dashboard", label: "Overview Dashboard", icon: LayoutDashboard },
  { id: "live", label: "Live Sensor Monitoring", icon: Activity },
  { id: "prediction", label: "Failure Prediction", icon: ShieldAlert },
  { id: "machines", label: "Machine Management", icon: Cpu },
  { id: "alerts", label: "Maintenance Alerts", icon: BellRing },
  { id: "analytics", label: "Sensor Analytics", icon: BarChart3 },
  { id: "model", label: "Model Performance", icon: Zap },
  { id: "history", label: "Historical Records", icon: History },
  { id: "dataset", label: "Dataset Management", icon: Database },
  { id: "settings", label: "Settings", icon: Settings },
] as const;

type PageId = (typeof navigation)[number]["id"];
type MachineForm = {
  machine_id: string;
  machine_name: string;
  machine_type: string;
  department: string;
  installation_date: string;
  operating_status: string;
  last_maintenance_date: string;
  product_type: string;
  notes: string;
};

const chartColors = ["#2563eb", "#0ea5e9", "#f59e0b", "#f97316", "#ef4444", "#10b981"];
const initialMachineForm = (): MachineForm => ({
  machine_id: "",
  machine_name: "",
  machine_type: "CNC Milling Center",
  department: "Machining Line A",
  installation_date: new Date().toISOString().slice(0, 10),
  operating_status: "Operational",
  last_maintenance_date: "",
  product_type: "M",
  notes: "",
});

function useResource<T>(path: string, refresh = 0) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    apiRequest<T>(path)
      .then((result) => {
        if (!active) return;
        setData(result);
        setError("");
      })
      .catch((reason: unknown) => {
        if (!active) return;
        setError(reason instanceof Error ? reason.message : "Could not load data.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [path, refresh]);

  return { data, loading, error };
}

function PageHeading({ title, description }: { title: string; description: string }) {
  return (
    <div className="page-heading">
      <div>
        <p className="eyebrow">INTELLIGENT PREDICTIVE MAINTENANCE</p>
        <h1>{title}</h1>
        <p className="muted">{description}</p>
      </div>
    </div>
  );
}

function Panel({
  title,
  action,
  children,
}: {
  title: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>{title}</h2>
        {action}
      </div>
      {children}
    </section>
  );
}

function Kpi({
  title,
  value,
  detail,
  tone = "blue",
}: {
  title: string;
  value: string | number;
  detail: string;
  tone?: string;
}) {
  return (
    <div className={`kpi-card tone-${tone}`}>
      <p>{title}</p>
      <strong>{value}</strong>
      <span>{detail}</span>
    </div>
  );
}

function Notice({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warning" | "success" }) {
  return <div className={`notice notice-${tone}`}>{children}</div>;
}

function ErrorNotice({ message }: { message: string }) {
  return message ? <Notice tone="warning">{message}</Notice> : null;
}

function Loading() {
  return (
    <div className="loading-state">
      <LoaderCircle className="spin" size={20} /> Loading data…
    </div>
  );
}

function Empty({ children }: { children: ReactNode }) {
  return <div className="empty-state">{children}</div>;
}

function DataTable({
  rows,
  columns,
}: {
  rows: Array<Record<string, unknown>>;
  columns?: string[];
}) {
  if (!rows.length) return <Empty>No records to display yet.</Empty>;
  const visibleColumns = columns ?? Object.keys(rows[0]).slice(0, 10);
  const display = (value: unknown) => {
    if (value === null || value === undefined || value === "") return "—";
    if (typeof value === "number" && Number.isFinite(value)) return Number(value.toFixed(3)).toString();
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
  };
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>{visibleColumns.map((column) => <th key={column}>{column.replaceAll("_", " ")}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={String(row.prediction_id ?? row.alert_id ?? row.record_id ?? row.machine_id ?? index)}>
              {visibleColumns.map((column) => (
                <td key={column}>{display(row[column])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RiskBadge({ risk }: { risk: string }) {
  return <span className={`risk-badge risk-${risk.toLowerCase()}`}>{risk}</span>;
}

function ChartFrame({ children }: { children: ReactNode }) {
  return <div className="chart-frame">{children}</div>;
}

function AppShell() {
  const [page, setPage] = useState<PageId>("dashboard");
  const [refresh, setRefresh] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const current = navigation.find((item) => item.id === page) ?? navigation[0];
  const refreshPage = () => setRefresh((value) => value + 1);

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <span className="brand-mark"><Wrench size={19} /></span>
          <div>
            <strong>Predictive<span>Maintenance</span></strong>
            <small>Industrial intelligence</small>
          </div>
        </div>
        <p className="nav-caption">WORKSPACE</p>
        <nav aria-label="Main navigation">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button
              className={`nav-item ${page === id ? "nav-active" : ""}`}
              key={id}
              onClick={() => {
                setPage(id);
                setSidebarOpen(false);
              }}
            >
              <Icon size={17} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="status-dot" /> Prediction service
          <small>Demo system · review alerts before acting</small>
        </div>
      </aside>
      <div className="main-column">
        <header className="topbar">
          <button className="mobile-menu" onClick={() => setSidebarOpen((open) => !open)} aria-label="Toggle navigation">
            <Boxes size={20} />
          </button>
          <div>
            <span className="topbar-section">{current.label}</span>
            <span className="topbar-subtitle">Equipment health and maintenance workspace</span>
          </div>
          <button className="icon-button" onClick={refreshPage} aria-label="Refresh current page" title="Refresh">
            <RefreshCw size={17} />
          </button>
        </header>
        <main className="content">
          <PageView key={`${page}-${refresh}`} page={page} />
          <footer className="app-footer">
            Statistical estimates and simulated channels are for demonstration, not safety-critical decisions.
          </footer>
        </main>
      </div>
    </div>
  );
}

function PageView({ page }: { page: PageId }) {
  switch (page) {
    case "dashboard":
      return <DashboardPage />;
    case "live":
      return <LivePage />;
    case "prediction":
      return <PredictionPage />;
    case "machines":
      return <MachinesPage />;
    case "alerts":
      return <AlertsPage />;
    case "analytics":
      return <AnalyticsPage />;
    case "model":
      return <ModelPage />;
    case "history":
      return <HistoryPage />;
    case "dataset":
      return <DatasetPage />;
    case "settings":
      return <SettingsPage />;
  }
}

function DashboardPage() {
  const { data: machines } = useResource<Machine[]>("machines");
  const [machineId, setMachineId] = useState("All");
  const path = machineId === "All" ? "dashboard" : `dashboard?machine_id=${encodeURIComponent(machineId)}`;
  const { data, loading, error } = useResource<DashboardData>(path);
  const kpis = data?.kpis;
  const riskData = kpis
    ? [
        { name: "Low", value: kpis.healthy_machines },
        { name: "Moderate", value: kpis.attention_machines },
        { name: "High", value: kpis.high_risk_machines },
        { name: "Critical", value: kpis.critical_risk_machines },
      ].filter((item) => item.value > 0)
    : [];
  const trendData = [...(data?.readings ?? [])].reverse().map((reading) => ({
    time: new Date(reading.recorded_at).toLocaleTimeString(),
    air: celsiusFromKelvin(reading.air_temp_k),
    process: celsiusFromKelvin(reading.process_temp_k),
    rpm: reading.rotational_speed_rpm,
    wear: reading.tool_wear_min,
  }));
  const predictionRisk = data?.predictions.reduce<Record<string, number>>((acc, item) => {
    acc[item.risk_category] = (acc[item.risk_category] ?? 0) + 1;
    return acc;
  }, {});
  const predictionBars = Object.entries(predictionRisk ?? {}).map(([name, value]) => ({ name, value }));

  return (
    <>
      <PageHeading title="Overview Dashboard" description="A focused view of fleet health, recent predictions, sensor trends, and maintenance alerts." />
      <div className="toolbar">
        <label className="field compact">
          <span>Show machine</span>
          <select value={machineId} onChange={(event) => setMachineId(event.target.value)}>
            <option value="All">All machines</option>
            {(machines ?? []).map((machine) => (
              <option value={machine.machine_id} key={machine.machine_id}>
                {machine.machine_id} · {machine.machine_name}
              </option>
            ))}
          </select>
        </label>
        {machineId !== "All" && <span className="muted">All metrics and charts are filtered to this machine.</span>}
      </div>
      <ErrorNotice message={error} />
      {loading && !data ? <Loading /> : null}
      {data && kpis && (
        <>
          <div className="kpi-grid">
            <Kpi title="Machines in view" value={kpis.total_machines} detail="Registered assets" />
            <Kpi title="Low risk" value={kpis.healthy_machines} detail="Current machine status" tone="green" />
            <Kpi title="Needs attention" value={kpis.attention_machines} detail="Moderate risk" tone="amber" />
            <Kpi title="High / critical" value={`${kpis.high_risk_machines} / ${kpis.critical_risk_machines}`} detail="Review recommended" tone="red" />
            <Kpi title="Predictions" value={kpis.total_predictions} detail="Saved evaluations" tone="cyan" />
            <Kpi title="Active alerts" value={kpis.active_alerts} detail="Open or acknowledged" tone="amber" />
            <Kpi title="Anomalies" value={kpis.anomalies_detected} detail="Unusual sensor patterns" tone="purple" />
            <Kpi title="Active model" value={data.active_model?.model_name ?? "Not trained"} detail={data.active_model?.model_version ?? "Train from Model Performance"} />
          </div>
          <div className="two-column">
            <Panel title="Machine health by current risk">
              {riskData.length ? (
                <ChartFrame><ResponsiveContainer><PieChart><Pie data={riskData} dataKey="value" nameKey="name" innerRadius={58} outerRadius={92} paddingAngle={3}>{riskData.map((item, index) => <Cell key={item.name} fill={chartColors[index + 1]} />)}</Pie><Tooltip /><Legend /></PieChart></ResponsiveContainer></ChartFrame>
              ) : <Empty>No machines registered yet. Add one in Machine Management.</Empty>}
            </Panel>
            <Panel title="Saved predictions by risk">
              {predictionBars.length ? (
                <ChartFrame><ResponsiveContainer><BarChart data={predictionBars}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" /><YAxis allowDecimals={false} /><Tooltip /><Bar dataKey="value" name="Predictions" fill="#2563eb" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></ChartFrame>
              ) : <Empty>Run a prediction to populate this chart.</Empty>}
            </Panel>
          </div>
          <Panel title="Recent sensor trends">
            {trendData.length ? (
              <ChartFrame><ResponsiveContainer><LineChart data={trendData}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="time" minTickGap={24} /><YAxis /><Tooltip /><Legend /><Line type="monotone" dataKey="air" name="Air temperature °C" stroke="#0ea5e9" dot={false} /><Line type="monotone" dataKey="process" name="Process temperature °C" stroke="#f97316" dot={false} /><Line type="monotone" dataKey="rpm" name="RPM" stroke="#7c3aed" dot={false} /></LineChart></ResponsiveContainer></ChartFrame>
            ) : <Empty>Sensor history appears after a prediction or monitoring step.</Empty>}
          </Panel>
          <Panel title="Registered machines">
            {data.machines.length ? <div className="machine-card-grid">{data.machines.map((machine) => <article className="machine-card" key={machine.machine_id}><div className="row-between"><strong>{machine.machine_id}</strong><RiskBadge risk={machine.current_risk_level} /></div><h3>{machine.machine_name}</h3><p>{machine.machine_type} · {machine.department}</p><small>{machine.operating_status} · Variant {machine.product_type}</small></article>)}</div> : <Empty>No machine matches this filter.</Empty>}
          </Panel>
          <Panel title="Recent maintenance alerts">
            <DataTable rows={data.recent_alerts as unknown as Array<Record<string, unknown>>} columns={["alert_id", "machine_id", "alert_type", "severity", "status", "created_at"]} />
          </Panel>
        </>
      )}
    </>
  );
}

function LivePage() {
  const { data: machines } = useResource<Machine[]>("machines");
  const { data: config } = useResource<AppConfig>("config");
  const [machineId, setMachineId] = useState("");
  const [profile, setProfile] = useState("Normal operation");
  const [seed, setSeed] = useState(42);
  const [step, setStep] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<Array<Record<string, number | string>>>([]);
  const [latest, setLatest] = useState<Record<string, unknown> | null>(null);

  const advance = useCallback(async () => {
    if (!machineId) return;
    const nextStep = step + 1;
    try {
      const result = await apiRequest<{
        step: number;
        reading: Reading;
        prediction: Prediction | null;
      }>("simulation/step", {
        method: "POST",
        body: jsonBody({ machine_id: machineId, profile, seed, step: nextStep }),
      });
      setStep(nextStep);
      setLatest(result as unknown as Record<string, unknown>);
      setHistory((previous) => [
        ...previous.slice(-59),
        {
          time: new Date().toLocaleTimeString(),
          air: celsiusFromKelvin(result.reading.air_temp_k),
          process: celsiusFromKelvin(result.reading.process_temp_k),
          rpm: result.reading.rotational_speed_rpm,
          risk: result.prediction ? result.prediction.failure_probability * 100 : 0,
        },
      ]);
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Simulation step failed.");
      setRunning(false);
    }
  }, [machineId, profile, seed, step]);

  useEffect(() => {
    if (!running) return;
    const timer = window.setTimeout(() => void advance(), 1200);
    return () => window.clearTimeout(timer);
  }, [advance, running]);

  const latestReading = latest?.reading as Reading | undefined;
  const latestPrediction = latest?.prediction as Prediction | null | undefined;

  return (
    <>
      <PageHeading title="Live Sensor Monitoring" description="Explore a reproducible simulated telemetry stream and its model output." />
      <Notice>Readings on this page are simulated. Vibration, pressure, and voltage are demonstration channels, not measurements from connected equipment.</Notice>
      <ErrorNotice message={error} />
      <Panel title="Simulation controls">
        <div className="form-grid four">
          <label className="field"><span>Machine</span><select value={machineId} onChange={(e) => { setMachineId(e.target.value); setStep(0); setHistory([]); setLatest(null); }}><option value="">Select a machine</option>{(machines ?? []).map((m) => <option key={m.machine_id} value={m.machine_id}>{m.machine_id} · {m.machine_name}</option>)}</select></label>
          <label className="field"><span>Operating profile</span><select value={profile} onChange={(e) => { setProfile(e.target.value); setStep(0); setHistory([]); }} >{(config?.simulation_profiles ?? ["Normal operation"]).map((item) => <option key={item}>{item}</option>)}</select></label>
          <label className="field"><span>Seed</span><input type="number" min={1} max={99999} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
          <div className="button-row align-end"><button className="button primary" disabled={!machineId || running} onClick={() => setRunning(true)}><Play size={16} /> Start</button><button className="button" onClick={() => setRunning(false)}><Pause size={16} /> Pause</button><button className="button" disabled={!machineId || running} onClick={() => void advance()}>Single step</button></div>
        </div>
        <p className="muted">Status: {running ? "Running" : "Paused"} · Step {step}</p>
      </Panel>
      {latestReading && (
        <>
          <div className="kpi-grid four">
            <Kpi title="Failure risk" value={latestPrediction ? formatPercent(latestPrediction.failure_probability) : "N/A"} detail={latestPrediction?.risk_category ?? "Model not loaded"} tone="red" />
            <Kpi title="Anomaly" value={latestPrediction?.anomaly_status ?? "Unknown"} detail="Separate from failure prediction" tone="purple" />
            <Kpi title="Temperature" value={`${celsiusFromKelvin(latestReading.process_temp_k).toFixed(1)}°C`} detail="Process temperature" tone="cyan" />
            <Kpi title="RPM / wear" value={`${latestReading.rotational_speed_rpm.toFixed(0)} / ${latestReading.tool_wear_min.toFixed(1)}`} detail="RPM / tool wear minutes" />
          </div>
          <Panel title="Simulated sensor stream">
            <ChartFrame><ResponsiveContainer><LineChart data={history}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="time" /><YAxis /><Tooltip /><Legend /><Line dataKey="air" name="Air °C" stroke="#0ea5e9" dot={false} /><Line dataKey="process" name="Process °C" stroke="#f97316" dot={false} /><Line dataKey="rpm" name="RPM" stroke="#7c3aed" dot={false} /></LineChart></ResponsiveContainer></ChartFrame>
          </Panel>
          {latestPrediction?.recommended_actions?.length ? <Panel title="Suggested inspection actions"><ul className="action-list">{latestPrediction.recommended_actions.map((item) => <li key={item}>{item}</li>)}</ul></Panel> : null}
        </>
      )}
      {!machines?.length && <Empty>Register a machine before starting a simulation.</Empty>}
    </>
  );
}

function PredictionPage() {
  const { data: machines } = useResource<Machine[]>("machines");
  const [error, setError] = useState("");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [busy, setBusy] = useState(false);
  const [machineId, setMachineId] = useState("");
  const [includeSimulated, setIncludeSimulated] = useState(false);
  const [values, setValues] = useState({
    product_type: "M",
    air_temp_c: 27,
    process_temp_c: 37.5,
    rotational_speed_rpm: 1500,
    torque_nm: 40,
    tool_wear_min: 80,
    vibration_mm_s: 2.5,
    pressure_bar: 6.5,
    voltage_v: 230,
  });
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const output = await apiRequest<Record<string, unknown>>("predictions", {
        method: "POST",
        body: jsonBody({
          machine_id: machineId,
          ...values,
          vibration_mm_s: includeSimulated ? values.vibration_mm_s : null,
          pressure_bar: includeSimulated ? values.pressure_bar : null,
          voltage_v: includeSimulated ? values.voltage_v : null,
          is_simulated: includeSimulated,
        }),
      });
      setResult(output);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Prediction failed.");
    } finally {
      setBusy(false);
    }
  }

  const resultProbability = Number(result?.failure_probability ?? 0);
  const contributions = (result?.contributing_features as Array<{ feature: string; contribution: number; direction: string; value: string }> | undefined) ?? [];
  const recommended = (result?.recommended_actions as string[] | undefined) ?? [];

  return (
    <>
      <PageHeading title="Failure Prediction" description="Estimate risk from one machine reading and review the model's contributing factors." />
      <ErrorNotice message={error} />
      {!machines?.length ? <Empty>Register a machine before running a prediction.</Empty> : (
        <Panel title="Sensor reading">
          <form onSubmit={submit}>
            <div className="form-grid three">
              <label className="field"><span>Machine</span><select required value={machineId} onChange={(e) => setMachineId(e.target.value)}>{machines.map((m) => <option key={m.machine_id} value={m.machine_id}>{m.machine_id} · {m.machine_name}</option>)}</select></label>
              <label className="field"><span>Product type</span><select value={values.product_type} onChange={(e) => setValues({ ...values, product_type: e.target.value })}><option>L</option><option>M</option><option>H</option></select></label>
              {([
                ["Air temperature °C", "air_temp_c"],
                ["Process temperature °C", "process_temp_c"],
                ["Rotational speed RPM", "rotational_speed_rpm"],
                ["Torque Nm", "torque_nm"],
                ["Tool wear min", "tool_wear_min"],
              ] as const).map(([label, key]) => <label className="field" key={key}><span>{label}</span><input required type="number" step="any" value={values[key]} onChange={(e) => setValues({ ...values, [key]: Number(e.target.value) })} /></label>)}
            </div>
            <label className="checkbox-field"><input type="checkbox" checked={includeSimulated} onChange={(e) => setIncludeSimulated(e.target.checked)} /> Include simulated vibration, pressure, and voltage channels</label>
            {includeSimulated && <div className="form-grid three">{([
              ["Vibration mm/s", "vibration_mm_s"],
              ["Pressure bar", "pressure_bar"],
              ["Voltage V", "voltage_v"],
            ] as const).map(([label, key]) => <label className="field" key={key}><span>{label} (simulated)</span><input type="number" step="any" value={values[key]} onChange={(e) => setValues({ ...values, [key]: Number(e.target.value) })} /></label>)}</div>}
            <button className="button primary" disabled={busy || !machineId} type="submit">{busy ? <LoaderCircle className="spin" size={16} /> : <ShieldAlert size={16} />} Run prediction</button>
          </form>
        </Panel>
      )}
      {result && (
        <>
          <div className="kpi-grid four">
            <Kpi title="Failure probability" value={formatPercent(resultProbability)} detail="Model estimate, not a guarantee" tone="red" />
            <Kpi title="Risk category" value={String(result.risk_category)} detail="Configured display thresholds" tone="amber" />
            <Kpi title="Predicted class" value={Number(result.predicted_failure_class) ? "Failure likely" : "No failure predicted"} detail="Binary model output" />
            <Kpi title="Anomaly" value={String((result.anomaly_result as { status?: string } | undefined)?.status ?? "Unknown")} detail="Separate anomaly detector" tone="purple" />
          </div>
          <div className="two-column">
            <Panel title="Factors influencing this prediction">
              {contributions.length ? <div className="contribution-list">{contributions.map((item) => <div className="contribution-row" key={item.feature}><div className="row-between"><strong>{item.feature}</strong><span>{item.value}</span></div><div className="contribution-track"><span className={item.contribution >= 0 ? "contribution-up" : "contribution-down"} style={{ width: `${Math.min(100, Math.abs(item.contribution) * 100)}%` }} /></div><small>{item.direction}</small></div>)}</div> : <Empty>No feature explanation is available.</Empty>}
            </Panel>
            <Panel title="Suggested inspection actions"><Notice tone="warning">Model explanations and suggested actions are not confirmed diagnoses.</Notice><ul className="action-list">{recommended.map((item) => <li key={item}>{item}</li>)}</ul></Panel>
          </div>
          <Notice tone="success">Prediction saved. New alerts: {((result.alerts_created as number[] | undefined) ?? []).length}.</Notice>
        </>
      )}
    </>
  );
}

function MachinesPage() {
  const [refresh, setRefresh] = useState(0);
  const { data: machines, loading, error } = useResource<Machine[]>("machines", refresh);
  const { data: config } = useResource<AppConfig>("config");
  const [form, setForm] = useState<MachineForm>(initialMachineForm);
  const [editingId, setEditingId] = useState("");
  const [inspectedId, setInspectedId] = useState("");
  const [message, setMessage] = useState("");
  const [errorText, setErrorText] = useState("");
  const [history, setHistory] = useState<{ readings: Reading[]; predictions: Prediction[]; maintenance: MaintenanceRecord[] } | null>(null);
  const [maintenanceForm, setMaintenanceForm] = useState({
    maintenance_type: "Preventive Inspection",
    description: "",
    performed_by: "Maintenance Engineering Team",
    maintenance_date: new Date().toISOString().slice(0, 10),
    outcome: "Completed",
    cost_estimate: 0,
  });

  async function saveMachine(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setErrorText("");
    setMessage("");
    const payload = { ...form, last_maintenance_date: form.last_maintenance_date || null };
    try {
      await apiRequest(editingId ? `machines/${encodeURIComponent(editingId)}` : "machines", {
        method: editingId ? "PUT" : "POST",
        body: jsonBody(payload),
      });
      setMessage(editingId ? "Machine updated." : "Machine registered.");
      setForm(initialMachineForm());
      setEditingId("");
      setInspectedId("");
      setHistory(null);
      setRefresh((value) => value + 1);
    } catch (reason) {
      setErrorText(reason instanceof Error ? reason.message : "Could not save machine.");
    }
  }

  function editMachine(machine: Machine) {
    setEditingId(machine.machine_id);
    setForm({
      machine_id: machine.machine_id,
      machine_name: machine.machine_name,
      machine_type: machine.machine_type,
      department: machine.department,
      installation_date: machine.installation_date,
      operating_status: machine.operating_status,
      last_maintenance_date: machine.last_maintenance_date ?? "",
      product_type: machine.product_type,
      notes: machine.notes ?? "",
    });
  }

  async function deleteMachine(machineId: string) {
    if (!window.confirm(`Delete ${machineId} and its associated records?`)) return;
    try {
      await apiRequest(`machines/${encodeURIComponent(machineId)}`, { method: "DELETE" });
      setMessage("Machine and linked records deleted.");
      setHistory(null);
      setRefresh((value) => value + 1);
    } catch (reason) {
      setErrorText(reason instanceof Error ? reason.message : "Could not delete machine.");
    }
  }

  async function inspectMachine(machineId: string) {
    setErrorText("");
    setHistory(null);
    setInspectedId(machineId);
    try {
      setHistory(await apiRequest(`machines/${encodeURIComponent(machineId)}/history`));
    } catch (reason) {
      setErrorText(reason instanceof Error ? reason.message : "Could not load machine history.");
    }
  }

  async function logMaintenance(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!inspectedId) return;
    try {
      await apiRequest("maintenance", {
        method: "POST",
        body: jsonBody({ ...maintenanceForm, machine_id: inspectedId }),
      });
      setMessage("Maintenance activity saved.");
      await inspectMachine(inspectedId);
    } catch (reason) {
      setErrorText(reason instanceof Error ? reason.message : "Could not save maintenance.");
    }
  }

  const machineTypes = config?.machine_types ?? ["CNC Milling Center"];
  const departments = config?.departments ?? ["Machining Line A"];
  const statuses = config?.operating_statuses ?? ["Operational"];

  return (
    <>
      <PageHeading title="Machine Management" description="Register equipment, edit asset details, and keep maintenance history with each machine." />
      <ErrorNotice message={error || errorText} />
      {message && <Notice tone="success">{message}</Notice>}
      <div className="two-column align-start">
        <Panel title={editingId ? `Edit ${editingId}` : "Register a machine"}>
          <form onSubmit={saveMachine}>
            <div className="form-grid two">
              <label className="field"><span>Machine ID</span><input required disabled={Boolean(editingId)} value={form.machine_id} onChange={(e) => setForm({ ...form, machine_id: e.target.value.toUpperCase() })} placeholder="MCH-101" /></label>
              <label className="field"><span>Machine name</span><input required value={form.machine_name} onChange={(e) => setForm({ ...form, machine_name: e.target.value })} /></label>
              <label className="field"><span>Machine type</span><select value={form.machine_type} onChange={(e) => setForm({ ...form, machine_type: e.target.value })}>{machineTypes.map((x) => <option key={x}>{x}</option>)}</select></label>
              <label className="field"><span>Department</span><select value={form.department} onChange={(e) => setForm({ ...form, department: e.target.value })}>{departments.map((x) => <option key={x}>{x}</option>)}</select></label>
              <label className="field"><span>Product variant</span><select value={form.product_type} onChange={(e) => setForm({ ...form, product_type: e.target.value })}><option>L</option><option>M</option><option>H</option></select></label>
              <label className="field"><span>Operating status</span><select value={form.operating_status} onChange={(e) => setForm({ ...form, operating_status: e.target.value })}>{statuses.map((x) => <option key={x}>{x}</option>)}</select></label>
              <label className="field"><span>Installation date</span><input type="date" required value={form.installation_date} onChange={(e) => setForm({ ...form, installation_date: e.target.value })} /></label>
              <label className="field"><span>Last maintenance</span><input type="date" value={form.last_maintenance_date} onChange={(e) => setForm({ ...form, last_maintenance_date: e.target.value })} /></label>
            </div>
            <label className="field"><span>Notes</span><textarea rows={2} value={form.notes} onChange={(e) => setForm({ ...form, notes: e.target.value })} /></label>
            <div className="button-row"><button className="button primary" type="submit"><Plus size={16} />{editingId ? "Save changes" : "Register machine"}</button>{editingId && <button className="button" type="button" onClick={() => { setEditingId(""); setForm(initialMachineForm()); }}>Cancel edit</button>}</div>
          </form>
        </Panel>
        <Panel title="Registered machines">
          {loading ? <Loading /> : <div className="table-wrap"><table><thead><tr><th>Machine</th><th>Status</th><th>Risk</th><th>Actions</th></tr></thead><tbody>{(machines ?? []).map((machine) => <tr key={machine.machine_id}><td><strong>{machine.machine_id}</strong><br />{machine.machine_name}</td><td>{machine.operating_status}</td><td><RiskBadge risk={machine.current_risk_level} /></td><td><div className="button-row"><button className="button small" onClick={() => editMachine(machine)}>Edit</button><button className="button small" onClick={() => void inspectMachine(machine.machine_id)}>Inspect</button><button className="button small danger" onClick={() => void deleteMachine(machine.machine_id)} aria-label={`Delete ${machine.machine_id}`}><Trash2 size={14} /></button></div></td></tr>)}</tbody></table></div>}
        </Panel>
      </div>
      {history && (
        <Panel title={`Asset history · ${inspectedId}`}>
          <div className="tab-content">
            <h3>Latest predictions</h3>
            <DataTable rows={history.predictions as unknown as Array<Record<string, unknown>>} columns={["prediction_id", "predicted_at", "failure_probability", "risk_category", "anomaly_status", "model_version"]} />
            <h3>Sensor readings</h3>
            <DataTable rows={history.readings as unknown as Array<Record<string, unknown>>} columns={["reading_id", "recorded_at", "air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]} />
            <h3>Maintenance log</h3>
            <DataTable rows={history.maintenance as unknown as Array<Record<string, unknown>>} />
            <form className="subform" onSubmit={(event) => void logMaintenance(event)}>
              <h3>Log maintenance</h3>
              <div className="form-grid three">
                <label className="field"><span>Type</span><select value={maintenanceForm.maintenance_type} onChange={(e) => setMaintenanceForm({ ...maintenanceForm, maintenance_type: e.target.value })}>{["Preventive Inspection", "Corrective Repair", "Tool Replacement", "Calibration", "Lubrication"].map((x) => <option key={x}>{x}</option>)}</select></label>
                <label className="field"><span>Performed by</span><input required value={maintenanceForm.performed_by} onChange={(e) => setMaintenanceForm({ ...maintenanceForm, performed_by: e.target.value })} /></label>
                <label className="field"><span>Date</span><input type="date" required value={maintenanceForm.maintenance_date} onChange={(e) => setMaintenanceForm({ ...maintenanceForm, maintenance_date: e.target.value })} /></label>
                <label className="field"><span>Outcome</span><select value={maintenanceForm.outcome} onChange={(e) => setMaintenanceForm({ ...maintenanceForm, outcome: e.target.value })}>{["Completed", "Follow-up Required", "Parts Ordered"].map((x) => <option key={x}>{x}</option>)}</select></label>
                <label className="field"><span>Estimated cost</span><input type="number" min={0} value={maintenanceForm.cost_estimate} onChange={(e) => setMaintenanceForm({ ...maintenanceForm, cost_estimate: Number(e.target.value) })} /></label>
              </div>
              <label className="field"><span>Work description</span><textarea required value={maintenanceForm.description} onChange={(e) => setMaintenanceForm({ ...maintenanceForm, description: e.target.value })} /></label>
              <button className="button primary" type="submit">Save maintenance record</button>
            </form>
          </div>
        </Panel>
      )}
    </>
  );
}

function AlertsPage() {
  const [machineId, setMachineId] = useState("All");
  const [status, setStatus] = useState("All");
  const [severity, setSeverity] = useState("All");
  const query = new URLSearchParams({ machine_id: machineId, status, severity }).toString();
  const [refresh, setRefresh] = useState(0);
  const { data: alerts, loading, error } = useResource<Alert[]>(`alerts?${query}`, refresh);
  const { data: machines } = useResource<Machine[]>("machines");

  async function update(alertId: number, next: string) {
    try {
      await apiRequest(`alerts/${alertId}/status`, { method: "PATCH", body: jsonBody({ status: next }) });
      setRefresh((value) => value + 1);
    } catch (reason) {
      window.alert(reason instanceof Error ? reason.message : "Could not update alert.");
    }
  }

  const openCount = alerts?.filter((item) => item.status === "Open").length ?? 0;
  const ackCount = alerts?.filter((item) => item.status === "Acknowledged").length ?? 0;
  const resolvedCount = alerts?.filter((item) => item.status === "Resolved").length ?? 0;
  return (
    <>
      <PageHeading title="Maintenance Alerts" description="Triage failure-risk warnings, sensor-limit breaches, and unusual operating patterns." />
      <ErrorNotice message={error} />
      <div className="kpi-grid three"><Kpi title="Open" value={openCount} detail="Not yet acknowledged" tone="red" /><Kpi title="Acknowledged" value={ackCount} detail="Under review" tone="amber" /><Kpi title="Resolved" value={resolvedCount} detail="Closed alerts" tone="green" /></div>
      <Panel title="Alert queue">
        <div className="toolbar filter-row">
          <label className="field compact"><span>Machine</span><select value={machineId} onChange={(e) => setMachineId(e.target.value)}><option>All</option>{(machines ?? []).map((m) => <option key={m.machine_id} value={m.machine_id}>{m.machine_id}</option>)}</select></label>
          <label className="field compact"><span>Status</span><select value={status} onChange={(e) => setStatus(e.target.value)}>{["All", "Open", "Acknowledged", "Resolved"].map((x) => <option key={x}>{x}</option>)}</select></label>
          <label className="field compact"><span>Severity</span><select value={severity} onChange={(e) => setSeverity(e.target.value)}>{["All", "Critical", "High", "Medium"].map((x) => <option key={x}>{x}</option>)}</select></label>
        </div>
        {loading ? <Loading /> : (alerts ?? []).length ? <div className="alert-list">{alerts?.map((alert) => <article className="alert-card" key={alert.alert_id}><div className="row-between"><div><span className={`severity severity-${alert.severity.toLowerCase()}`}>{alert.severity}</span><strong> #{alert.alert_id} · {alert.machine_id} · {alert.alert_type}</strong></div><span>{alert.status}</span></div><p>{alert.triggering_sensor_info}</p><small>{alert.suggested_action}</small><div className="button-row">{alert.status === "Open" && <button className="button small" onClick={() => void update(alert.alert_id, "Acknowledged")}>Acknowledge</button>}{alert.status !== "Resolved" && <button className="button small primary" onClick={() => void update(alert.alert_id, "Resolved")}>Resolve</button>}</div></article>)}</div> : <Empty>No alerts match these filters.</Empty>}
      </Panel>
    </>
  );
}

const analyticsColumns = [
  { key: "air_temp_k", label: "Air temp" },
  { key: "process_temp_k", label: "Process temp" },
  { key: "rotational_speed_rpm", label: "RPM" },
  { key: "torque_nm", label: "Torque" },
  { key: "tool_wear_min", label: "Tool wear" },
] as const;

function correlationCoefficient(
  rows: Prediction[],
  left: (typeof analyticsColumns)[number]["key"],
  right: (typeof analyticsColumns)[number]["key"],
) {
  if (rows.length < 2) return 0;
  const leftValues = rows.map((row) => row[left]);
  const rightValues = rows.map((row) => row[right]);
  const leftMean = leftValues.reduce((sum, value) => sum + value, 0) / rows.length;
  const rightMean = rightValues.reduce((sum, value) => sum + value, 0) / rows.length;
  const numerator = rows.reduce(
    (sum, _, index) => sum + (leftValues[index] - leftMean) * (rightValues[index] - rightMean),
    0,
  );
  const leftVariance = leftValues.reduce((sum, value) => sum + (value - leftMean) ** 2, 0);
  const rightVariance = rightValues.reduce((sum, value) => sum + (value - rightMean) ** 2, 0);
  const denominator = Math.sqrt(leftVariance * rightVariance);
  return denominator ? numerator / denominator : 0;
}

function AnalyticsPage() {
  const { data: machines } = useResource<Machine[]>("machines");
  const [machineId, setMachineId] = useState("All");
  const [risk, setRisk] = useState("All");
  const path = `analytics?machine_id=${encodeURIComponent(machineId)}&risk_category=${encodeURIComponent(risk)}`;
  const { data, loading, error } = useResource<Prediction[]>(path);
  const trend = [...(data ?? [])].reverse().map((row) => ({
    time: new Date(row.predicted_at).toLocaleString(),
    process: celsiusFromKelvin(row.process_temp_k),
    rpm: row.rotational_speed_rpm,
    torque: row.torque_nm,
    risk: row.failure_probability * 100,
  }));
  const anomalies = Object.values((data ?? []).reduce<Record<string, { machine: string; normal: number; anomalous: number }>>((acc, row) => {
    const entry = acc[row.machine_id] ?? { machine: row.machine_id, normal: 0, anomalous: 0 };
    entry[row.anomaly_status === "Anomalous" ? "anomalous" : "normal"] += 1;
    acc[row.machine_id] = entry;
    return acc;
  }, {}));
  const sensorAverages = analyticsColumns.map(({ key, label }) => ({ sensor: label, avg: data?.length ? Number((data.reduce((sum, row) => sum + row[key], 0) / data.length).toFixed(3)) : 0 }));
  const correlationRows = analyticsColumns.map((row) => {
    const values: Record<string, string | number> = { sensor: row.label };
    for (const column of analyticsColumns) {
      values[column.label] = correlationCoefficient(data ?? [], row.key, column.key);
    }
    return values;
  });
  return (
    <>
      <PageHeading title="Sensor Analytics" description="Explore historical sensor distributions, trends, anomalies, and machine-level comparisons." />
      <ErrorNotice message={error} />
      <div className="toolbar filter-row">
        <label className="field compact"><span>Machine</span><select value={machineId} onChange={(e) => setMachineId(e.target.value)}><option>All</option>{(machines ?? []).map((m) => <option key={m.machine_id} value={m.machine_id}>{m.machine_id}</option>)}</select></label>
        <label className="field compact"><span>Risk category</span><select value={risk} onChange={(e) => setRisk(e.target.value)}>{["All", "Low", "Moderate", "High", "Critical"].map((x) => <option key={x}>{x}</option>)}</select></label>
        <button className="button" onClick={() => downloadCsv("sensor-analytics.csv", (data ?? []) as unknown as Array<Record<string, unknown>>)}>Export CSV</button>
      </div>
      {loading && !data ? <Loading /> : data?.length ? <>
        <div className="two-column">
          <Panel title="Process temperature over time"><ChartFrame><ResponsiveContainer><LineChart data={trend}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="time" hide /><YAxis /><Tooltip /><Line dataKey="process" name="Process °C" stroke="#f97316" dot={false} /></LineChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title="Failure risk over time"><ChartFrame><ResponsiveContainer><AreaChart data={trend}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="time" hide /><YAxis unit="%" /><Tooltip /><Area dataKey="risk" name="Failure risk" stroke="#ef4444" fill="#fee2e2" /></AreaChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title="Sensor averages in filtered records"><ChartFrame><ResponsiveContainer><BarChart data={sensorAverages}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="sensor" angle={-20} textAnchor="end" height={65} /><YAxis /><Tooltip /><Bar dataKey="avg" fill="#2563eb" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title="Anomaly readings by machine"><ChartFrame><ResponsiveContainer><BarChart data={anomalies}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="machine" /><YAxis allowDecimals={false} /><Tooltip /><Legend /><Bar dataKey="normal" stackId="a" fill="#10b981" /><Bar dataKey="anomalous" stackId="a" fill="#ef4444" /></BarChart></ResponsiveContainer></ChartFrame></Panel>
        </div>
        <Panel title="Sensor correlation matrix">
          <div className="table-wrap"><table><thead><tr><th>Sensor</th>{analyticsColumns.map((column) => <th key={column.key}>{column.label}</th>)}</tr></thead><tbody>{correlationRows.map((row) => <tr key={String(row.sensor)}><th>{row.sensor}</th>{analyticsColumns.map((column) => {
            const value = Number(row[column.label]);
            return <td key={column.key} style={{ backgroundColor: `rgba(37, 99, 235, ${Math.abs(value) * 0.65})`, color: Math.abs(value) > 0.55 ? "white" : "inherit" }}>{value.toFixed(2)}</td>;
          })}</tr>)}</tbody></table></div>
        </Panel>
        <Panel title="Filtered prediction records"><DataTable rows={data as unknown as Array<Record<string, unknown>>} columns={["prediction_id", "machine_id", "predicted_at", "failure_probability", "risk_category", "anomaly_status", "is_simulated"]} /></Panel>
      </> : <Empty>No predictions yet. Run Failure Prediction or Live Sensor Monitoring first.</Empty>}
    </>
  );
}

function ModelPage() {
  const [refresh, setRefresh] = useState(0);
  const { data, loading, error } = useResource<{ active_model: ModelSummary | null; versions: Array<Record<string, unknown>> }>("model", refresh);
  const { data: runtimeConfig } = useResource<{ full_grid_training_enabled: boolean }>("config");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  async function train(fastMode: boolean) {
    setBusy(true);
    setMessage("");
    try {
      const result = await apiRequest<ModelSummary>("model/train", { method: "POST", body: jsonBody({ fast_mode: fastMode }) });
      setMessage(`Activated ${result.model_name} (${result.model_version}).`);
      setRefresh((value) => value + 1);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : "Model training failed.");
    } finally {
      setBusy(false);
    }
  }
  const model = data?.active_model;
  const metrics = model?.metrics;
  const modelNames = Object.keys(model?.model_comparison ?? {});
  const comparisonMetrics = ["precision", "recall", "f1_score", "roc_auc", "pr_auc"];
  const comparison = comparisonMetrics.map((key) => {
    const row: Record<string, string | number> = { metric: key.replace("_", " ").toUpperCase() };
    for (const name of modelNames) {
      row[name] = model?.model_comparison[name]?.[key] ?? 0;
    }
    return row;
  });
  const importance = model?.feature_importances ?? [];
  const curve = metrics?.roc_curve?.fpr.map((fpr, index) => ({ fpr, tpr: metrics.roc_curve?.tpr[index] ?? 0 })) ?? [];
  const prCurve = metrics?.pr_curve?.recall.map((recall, index) => ({ recall, precision: metrics.pr_curve?.precision[index] ?? 0 })) ?? [];
  const matrix = metrics?.confusion_matrix ?? [];
  return (
    <>
      <PageHeading title="Model Performance" description="Review test metrics and retrain the failure-risk and anomaly pipeline." />
      <ErrorNotice message={error} />
      {message && <Notice tone={["failed", "No ", "exceeds", "disabled"].some((word) => message.toLowerCase().includes(word.toLowerCase())) ? "warning" : "success"}>{message}</Notice>}
      <Panel title="Train or retrain">
        <p className="muted">Training compares the available classifiers, calibrates the selected model, and refreshes the active artifact. Fast mode reduces the search grid.</p>
        <div className="button-row"><button className="button primary" disabled={busy} onClick={() => void train(true)}>{busy ? <LoaderCircle className="spin" size={16} /> : <Zap size={16} />} Train (fast)</button>{runtimeConfig?.full_grid_training_enabled ? <button className="button" disabled={busy} onClick={() => void train(false)}>Full grid search</button> : runtimeConfig && <span className="muted">Full grid search is disabled on Vercel to stay within its function time limit.</span>}</div>
      </Panel>
      {loading && !data ? <Loading /> : model ? <>
        <div className="kpi-grid four">
          <Kpi title="Active model" value={model.model_name} detail={model.model_version} />
          <Kpi title="PR-AUC" value={metrics?.pr_auc?.toFixed(3) ?? "—"} detail="Precision-recall score" tone="cyan" />
          <Kpi title="ROC-AUC" value={metrics?.roc_auc?.toFixed(3) ?? "—"} detail="Ranking discrimination" tone="green" />
          <Kpi title="Precision / Recall" value={`${metrics?.precision?.toFixed(2) ?? "—"} / ${metrics?.recall?.toFixed(2) ?? "—"}`} detail="Held-out test metrics" tone="amber" />
        </div>
        <Notice>{model.selection_rationale}</Notice>
        <div className="two-column">
          <Panel title="Candidate model comparison"><ChartFrame><ResponsiveContainer><BarChart data={comparison}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="metric" /><YAxis domain={[0, 1]} /><Tooltip /><Legend />{modelNames.map((name, index) => <Bar key={name} dataKey={name} fill={chartColors[index % chartColors.length]} />)}</BarChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title="Global feature importance"><ChartFrame><ResponsiveContainer><BarChart data={importance.slice(0, 10)} layout="vertical" margin={{ left: 30 }}><CartesianGrid strokeDasharray="3 3" horizontal={false} /><XAxis type="number" /><YAxis type="category" dataKey="feature" width={130} /><Tooltip /><Bar dataKey="importance" fill="#0ea5e9" /></BarChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title={`ROC curve · AUC ${metrics?.roc_auc?.toFixed(3) ?? "—"}`}><ChartFrame><ResponsiveContainer><LineChart data={curve}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="fpr" type="number" domain={[0, 1]} name="False positive rate" /><YAxis dataKey="tpr" type="number" domain={[0, 1]} name="True positive rate" /><Tooltip /><Line dataKey="tpr" stroke="#2563eb" dot={false} /></LineChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title={`Precision-recall curve · PR-AUC ${metrics?.pr_auc?.toFixed(3) ?? "—"}`}><ChartFrame><ResponsiveContainer><LineChart data={prCurve}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="recall" type="number" domain={[0, 1]} /><YAxis dataKey="precision" type="number" domain={[0, 1]} /><Tooltip /><Line dataKey="precision" stroke="#f97316" dot={false} /></LineChart></ResponsiveContainer></ChartFrame></Panel>
        </div>
        <Panel title="Confusion matrix (held-out test set)">{matrix.length ? <div className="confusion-grid"><span>Actual / predicted</span><span>No failure</span><span>Failure</span><span>No failure</span><strong>{matrix[0]?.[0] ?? 0}</strong><strong>{matrix[0]?.[1] ?? 0}</strong><span>Failure</span><strong>{matrix[1]?.[0] ?? 0}</strong><strong>{matrix[1]?.[1] ?? 0}</strong></div> : <Empty>No confusion matrix available.</Empty>}</Panel>
        <Panel title="Saved model versions"><DataTable rows={data.versions} columns={["model_version", "model_name", "trained_at", "training_records", "testing_records", "is_active"]} /></Panel>
      </> : <Empty>No model is loaded. Load a dataset, then train a model above.</Empty>}
    </>
  );
}

function HistoryPage() {
  const [refresh] = useState(0);
  const { data: predictions, loading, error } = useResource<Prediction[]>("predictions?limit=2000", refresh);
  const { data: maintenance } = useResource<MaintenanceRecord[]>("maintenance?limit=2000");
  const [query, setQuery] = useState("");
  const [risk, setRisk] = useState("All");
  const filtered = (predictions ?? []).filter((row) => {
    const matchesText = !query || `${row.machine_id} ${row.model_version} ${row.anomaly_status}`.toLowerCase().includes(query.toLowerCase());
    return matchesText && (risk === "All" || row.risk_category === risk);
  });
  return (
    <>
      <PageHeading title="Historical Records" description="Search saved predictions, compare readings, and export prediction or maintenance logs." />
      <ErrorNotice message={error} />
      <Panel title="Prediction history">
        <div className="toolbar filter-row"><label className="field compact"><span>Search</span><input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Machine, model version, anomaly" /></label><label className="field compact"><span>Risk</span><select value={risk} onChange={(e) => setRisk(e.target.value)}>{["All", "Low", "Moderate", "High", "Critical"].map((x) => <option key={x}>{x}</option>)}</select></label><button className="button" onClick={() => downloadCsv("prediction-history.csv", filtered as unknown as Array<Record<string, unknown>>)}>Export predictions</button></div>
        {loading ? <Loading /> : <DataTable rows={filtered as unknown as Array<Record<string, unknown>>} columns={["prediction_id", "machine_id", "predicted_at", "failure_probability", "risk_category", "anomaly_status", "model_version"]} />}
      </Panel>
      <Panel title="Maintenance history"><div className="toolbar"><button className="button" onClick={() => downloadCsv("maintenance-history.csv", (maintenance ?? []) as unknown as Array<Record<string, unknown>>)}>Export maintenance</button></div><DataTable rows={(maintenance ?? []) as unknown as Array<Record<string, unknown>>} columns={["record_id", "machine_id", "maintenance_type", "maintenance_date", "performed_by", "outcome", "cost_estimate"]} /></Panel>
    </>
  );
}

function DatasetPage() {
  const [refresh, setRefresh] = useState(0);
  const { data, loading, error } = useResource<{
    dataset: Record<string, unknown> | null;
    summary: Record<string, unknown> | null;
    preview: Array<Record<string, unknown>>;
    eda: { target_counts: Array<{ class: number; count: number }>; failure_mode_counts: Record<string, number>; correlation: Array<Record<string, unknown>>; feature_documentation: Array<Record<string, unknown>>; engineered_preview: Array<Record<string, unknown>> } | null;
  }>("dataset", refresh);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  async function loadOfficial() {
    setBusy(true);
    setMessage("");
    try {
      const result = await apiRequest<{ rows: number; summary: { failure_rate: number } }>("dataset/download", { method: "POST" });
      setMessage(`Loaded ${result.rows.toLocaleString()} cleaned rows; failure rate ${(result.summary.failure_rate * 100).toFixed(2)}%.`);
      setRefresh((value) => value + 1);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : "Dataset download failed.");
    } finally {
      setBusy(false);
    }
  }
  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const input = event.currentTarget.elements.namedItem("dataset-file");
    const file = input instanceof HTMLInputElement ? input.files?.[0] : undefined;
    if (!file) return;
    if (file.size > 4 * 1024 * 1024) {
      setMessage("Dataset upload exceeds the 4 MB limit.");
      return;
    }
    const form = new FormData();
    form.set("file", file);
    setBusy(true);
    try {
      const result = await apiRequest<{ rows: number }>("dataset/upload", { method: "POST", body: form });
      setMessage(`Validated and saved ${result.rows.toLocaleString()} cleaned rows.`);
      setRefresh((value) => value + 1);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : "Dataset upload failed.");
    } finally {
      setBusy(false);
    }
  }
  const summary = data?.summary;
  return (
    <>
      <PageHeading title="Dataset Management" description="Load or upload the AI4I dataset, review quality, and inspect engineered features." />
      <ErrorNotice message={error} />
      {message && <Notice tone={["failed", "exceeds"].some((word) => message.toLowerCase().includes(word)) ? "warning" : "success"}>{message}</Notice>}
      <Panel title="Load dataset">
        <div className="two-column">
          <div><h3>Official UCI dataset</h3><p className="muted">Download and validate the AI4I 2020 predictive-maintenance CSV.</p><button className="button primary" disabled={busy} onClick={() => void loadOfficial()}>{busy ? <LoaderCircle className="spin" size={16} /> : <Database size={16} />} Download / load UCI dataset</button></div>
          <form onSubmit={(event) => void upload(event)}><h3>Upload CSV</h3><p className="muted">The file must match the supported AI4I dataset schema and be no larger than 4 MB.</p><div className="button-row"><input name="dataset-file" type="file" accept=".csv,text/csv" required /><button className="button" disabled={busy} type="submit">Upload and validate</button></div></form>
        </div>
      </Panel>
      {loading && !data ? <Loading /> : summary ? <>
        <div className="kpi-grid four"><Kpi title="Cleaned records" value={Number(summary.final_rows ?? 0).toLocaleString()} detail={`From ${Number(summary.initial_rows ?? 0).toLocaleString()} input rows`} /><Kpi title="Failure cases" value={Number(summary.failure_count ?? 0).toLocaleString()} detail={`Failure rate ${formatPercent(Number(summary.failure_rate ?? 0))}`} tone="red" /><Kpi title="Rows removed" value={Number(summary.exact_duplicates_removed ?? 0) + Number(summary.udi_duplicates_removed ?? 0) + Number(summary.invalid_sensor_rows_removed ?? 0)} detail="Duplicates / invalid readings" tone="amber" /><Kpi title="Features" value={data.preview.length ? Object.keys(data.preview[0]).length : "—"} detail="Dataset columns" tone="green" /></div>
        <div className="two-column">
          <Panel title="Failure class balance"><ChartFrame><ResponsiveContainer><BarChart data={data.eda?.target_counts ?? []}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="class" /><YAxis allowDecimals={false} /><Tooltip /><Bar dataKey="count" fill="#2563eb" /></BarChart></ResponsiveContainer></ChartFrame></Panel>
          <Panel title="Failure mode counts (exploration only)"><ChartFrame><ResponsiveContainer><BarChart data={Object.entries(data.eda?.failure_mode_counts ?? {}).map(([mode, count]) => ({ mode, count }))}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="mode" /><YAxis allowDecimals={false} /><Tooltip /><Bar dataKey="count" fill="#f97316" /></BarChart></ResponsiveContainer></ChartFrame></Panel>
        </div>
        <Panel title="Dataset sensor correlations"><DataTable rows={data.eda?.correlation ?? []} /></Panel>
        <Panel title="Feature engineering and leakage prevention"><Notice>Identifiers, target labels, and failure-mode columns are excluded from model inputs to prevent target leakage.</Notice><DataTable rows={data.eda?.feature_documentation ?? []} columns={["feature", "category", "description"]} /></Panel>
        <Panel title="Sample cleaned records"><DataTable rows={data.preview} /></Panel>
      </> : <Empty>No dataset loaded yet. Download the official dataset or upload a compatible CSV.</Empty>}
    </>
  );
}

function SettingsPage() {
  const [refresh, setRefresh] = useState(0);
  const { data, loading, error } = useResource<{
    risk_thresholds: { low_max: number; moderate_max: number; high_max: number };
    sensor_limits: Record<string, number>;
    storage: { database_initialized: boolean; record_counts: Record<string, number> };
  }>("settings", refresh);
  const [message, setMessage] = useState("");
  async function save(path: string, body: unknown) {
    try {
      await apiRequest(path, { method: "PUT", body: jsonBody(body) });
      setMessage("Settings saved.");
      setRefresh((value) => value + 1);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : "Could not save settings.");
    }
  }
  if (loading && !data) return <><PageHeading title="Settings" description="Configure risk display bands and sensor operating limits used by the alert rules." /><Loading /></>;
  if (data) {
    return (
      <SettingsEditor
        data={data}
        message={message}
        onSave={save}
      />
    );
  }
  return (
    <>
      <PageHeading title="Settings" description="Configure risk display bands and sensor operating limits used by the alert rules." />
      <ErrorNotice message={error} />
      {!loading && <Empty>{error || "Could not load settings."}</Empty>}
    </>
  );
}

function SettingsEditor({
  data,
  message,
  onSave,
}: {
  data: {
    risk_thresholds: { low_max: number; moderate_max: number; high_max: number };
    sensor_limits: Record<string, number>;
    storage: { database_initialized: boolean; record_counts: Record<string, number> };
  };
  message: string;
  onSave: (path: string, body: unknown) => Promise<void>;
}) {
  const [risk, setRisk] = useState(data.risk_thresholds);
  const [limits, setLimits] = useState(data.sensor_limits);
  return (
    <>
      <PageHeading title="Settings" description="Configure risk display bands and sensor operating limits used by the alert rules." />
      {message && <Notice tone={message.includes("saved") ? "success" : "warning"}>{message}</Notice>}
      <Notice tone="warning">These are application review thresholds, not certified industrial safety limits.</Notice>
      <div className="two-column align-start">
        <Panel title="Risk category thresholds">
          <div className="form-grid three">{(["low_max", "moderate_max", "high_max"] as const).map((key) => <label className="field" key={key}><span>{key.replace("_", " ")} (%)</span><input type="number" min={1} max={99} value={Math.round(risk[key] * 100)} onChange={(e) => setRisk({ ...risk, [key]: Number(e.target.value) / 100 })} /></label>)}</div>
          <button className="button primary" onClick={() => void onSave("settings/risk-thresholds", risk)}>Save risk thresholds</button>
        </Panel>
        <Panel title="Sensor operating limits">
          <div className="form-grid two">{Object.entries(limits).map(([key, value]) => <label className="field" key={key}><span>{key.replaceAll("_", " ")}</span><input type="number" step="any" value={value} onChange={(e) => setLimits({ ...limits, [key]: Number(e.target.value) })} /></label>)}</div>
          <button className="button primary" onClick={() => void onSave("settings/sensor-limits", limits)}>Save sensor limits</button>
        </Panel>
      </div>
      <Panel title="Storage diagnostics"><p><strong>Database initialized:</strong> {data.storage.database_initialized ? "Yes" : "No"}</p><ul>{Object.entries(data.storage.record_counts).map(([table, count]) => <li key={table}>{table.replaceAll("_", " ")}: {count.toLocaleString()}</li>)}</ul></Panel>
    </>
  );
}

export default function MaintenanceApp() {
  return <AppShell />;
}
