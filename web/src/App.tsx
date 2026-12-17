import { useEffect, useState } from "react";

type Tab = "simulation" | "learning" | "experiments";

interface Snapshot {
  id: string;
  t_start: number;
  t_end: number;
  channels: { channel: string; unit: string; mean: number | null; peak: number | null; slope: number | null; missing_fraction: number }[];
}

interface Telemetry {
  times: number[];
  x_mm: number[];
  y_mm: number[];
  z_mm: number[];
  spindle_temp_c: (number | null)[];
  vibration_rms_mm_s: (number | null)[];
  spindle_load_pct: (number | null)[];
  coolant_flow_l_min: (number | null)[];
}

function SignalChart({ title, unit, values }: { title: string; unit: string; values: (number | null)[] }) {
  const valid = values.filter((v): v is number => v !== null);
  const min = valid.length ? Math.min(...valid) : 0;
  const max = valid.length ? Math.max(...valid) : 1;
  const span = max - min || 1;
  const w = 320;
  const h = 70;
  const pts = values
    .map((v, i) => {
      if (v === null) return null;
      const x = (i / Math.max(1, values.length - 1)) * w;
      const y = h - ((v - min) / span) * (h - 10) - 5;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .filter(Boolean)
    .join(" ");

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
        <strong>{title}</strong>
        <span style={{ color: "var(--muted)" }}>{unit} ({valid.length}/{values.length} valid)</span>
      </div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} style={{ background: "var(--surface)", borderRadius: 4 }}>
        {pts && <polyline fill="none" stroke="#1747b7" strokeWidth="2" points={pts} />}
      </svg>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("simulation");
  const [health, setHealth] = useState<any>(null);
  const [scenarioClass, setScenarioClass] = useState("stable");
  const [seed, setSeed] = useState(42);
  const [episodeId, setEpisodeId] = useState<string>("");
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [selectedSnapIdx, setSelectedSnapIdx] = useState(0);
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [question, setQuestion] = useState("");
  const [responseId, setResponseId] = useState<string>("");
  const [diagnosisText, setDiagnosisText] = useState<string>("");
  const [statusMsg, setStatusMsg] = useState<string>("Ready");
  const [feedbackText, setFeedbackText] = useState("");
  const [feedbackList, setFeedbackList] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);

  const refreshMeta = async () => {
    try {
      const h = await fetch("/api/health").then((r) => r.json());
      setHealth(h);
      const fb = await fetch("/api/feedback").then((r) => r.json());
      setFeedbackList(fb);
      const md = await fetch("/api/models").then((r) => r.json());
      setModels(md);
    } catch {
      setStatusMsg("API connection unavailable");
    }
  };

  useEffect(() => {
    refreshMeta();
  }, []);

  const runEpisode = async () => {
    setStatusMsg("Generating episode...");
    const res = await fetch("/api/episodes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: "cnc", scenario_class: scenarioClass, seed }),
    });
    const data = await res.json();
    setEpisodeId(data.episode_id);
    setSnapshots(data.snapshots);
    setSelectedSnapIdx(0);
    setTelemetry(data.telemetry);
    setDiagnosisText("");
    setResponseId("");
    setStatusMsg(`Episode ${data.episode_id} loaded (Simulation, seed=${seed})`);
  };

  const askDiagnosis = async () => {
    const snap = snapshots[selectedSnapIdx];
    if (!snap) return;
    setStatusMsg("Enqueuing diagnosis...");
    const res = await fetch("/api/diagnoses", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ snapshot_id: snap.id, question: question || null }),
    });
    if (!res.ok) {
      const err = await res.json();
      setStatusMsg(`Error ${res.status}: ${err.detail}`);
      return;
    }
    const { job_id } = await res.json();
    setStatusMsg(`Diagnosis queued (${job_id})`);
    for (let i = 0; i < 40; i++) {
      await new Promise((r) => setTimeout(r, 500));
      const j = await fetch(`/api/jobs/${job_id}`).then((r) => r.json());
      if (j.job.status === "completed") {
        const lastEvt = j.events[j.events.length - 1];
        const m = JSON.parse(lastEvt.metrics_json || "{}");
        setDiagnosisText(m.raw_output || "");
        setResponseId(m.response_id || "");
        setStatusMsg("Diagnosis completed");
        return;
      }
      if (j.job.status === "failed") {
        setStatusMsg(`Job failed: ${j.job.error}`);
        return;
      }
    }
  };

  const sendFeedback = async (vote?: "like" | "dislike") => {
    if (!responseId) return;
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ response_id: responseId, raw_text: feedbackText, vote: vote || null, consent_scope: true }),
    });
    const data = await res.json();
    setStatusMsg(`Feedback recorded: intent=${data.feedback.intent}, supported=${data.evidence_check.evidence_supported}`);
    setFeedbackText("");
    refreshMeta();
  };

  const activeSnap = snapshots[selectedSnapIdx];
  const cursorIdx = telemetry ? Math.min(telemetry.times.length - 1, selectedSnapIdx * 50 + 25) : 0;

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="controls-row">
          <strong>RLHF for SLMs</strong>
          <nav className="nav-tabs" aria-label="Primary">
            {(["simulation", "learning", "experiments"] as Tab[]).map((t) => (
              <button key={t} className={`nav-btn ${tab === t ? "active" : ""}`} onClick={() => setTab(t)}>
                {t.charAt(0).toUpperCase() + t.slice(1)}
              </button>
            ))}
          </nav>
        </div>
        <div className="status-pills">
          <span className="pill">{health?.offline ? "Offline mode" : "Online"}</span>
          <span className="pill">Simulated CNC (Not Physical)</span>
          <span className={`pill ${health?.active_model ? "" : "warn"}`}>
            Model: {health?.active_model ? health.active_model.id : "None active"}
          </span>
        </div>
      </header>

      {tab === "simulation" && (
        <main className="main-grid">
          <section className="left-pane">
            <div className="card controls-row">
              <label>
                Scenario{" "}
                <select value={scenarioClass} onChange={(e) => setScenarioClass(e.target.value)}>
                  <option value="stable">Stable</option>
                  <option value="progressive_load">Progressive Load</option>
                  <option value="oscillatory">Oscillatory</option>
                  <option value="sensor_dropout">Sensor Dropout</option>
                  <option value="insufficient_evidence">Insufficient Evidence</option>
                </select>
              </label>
              <label>
                Seed <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} style={{ width: 72 }} />
              </label>
              <button className="primary" onClick={runEpisode}>Start / Replay</button>
              {snapshots.length > 0 && (
                <label>
                  Window{" "}
                  <select value={selectedSnapIdx} onChange={(e) => setSelectedSnapIdx(Number(e.target.value))}>
                    {snapshots.map((s, idx) => (
                      <option key={s.id} value={idx}>{s.t_start.toFixed(1)}–{s.t_end.toFixed(1)}s</option>
                    ))}
                  </select>
                </label>
              )}
            </div>

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                <strong>Three-Axis Milling View (Orthographic)</strong>
                <span style={{ color: "var(--muted)", fontSize: 12 }}>
                  {telemetry
                    ? `X=${telemetry.x_mm[cursorIdx]} mm · Y=${telemetry.y_mm[cursorIdx]} mm · Z=${telemetry.z_mm[cursorIdx]} mm`
                    : "No episode loaded"}
                </span>
              </div>
              <svg width="100%" height="150" viewBox="0 0 600 150" style={{ background: "var(--surface)", borderRadius: 4 }}>
                <rect x="140" y="35" width="320" height="80" fill="#ffffff" stroke="#d9dde5" strokeWidth="2" />
                {telemetry && (
                  <circle
                    cx={300 + (telemetry.x_mm[cursorIdx] || 0) * 1.2}
                    cy={75 + (telemetry.y_mm[cursorIdx] || 0) * 0.35}
                    r="8"
                    fill="#1747b7"
                  />
                )}
                <text x="16" y="24" fontSize="11" fill="#5a6475">Commanded X/Y/Z toolpath (independent of fault model)</text>
              </svg>
            </div>

            {telemetry && (
              <div className="charts-grid">
                <SignalChart title="Spindle Temp" unit="C" values={telemetry.spindle_temp_c} />
                <SignalChart title="Vibration RMS" unit="mm/s" values={telemetry.vibration_rms_mm_s} />
                <SignalChart title="Spindle Load" unit="%" values={telemetry.spindle_load_pct} />
                <SignalChart title="Coolant Flow" unit="L/min" values={telemetry.coolant_flow_l_min} />
              </div>
            )}
          </section>

          <aside className="right-pane">
            <div className="card">
              <strong>Diagnostic Assistant</strong>
              {activeSnap && (
                <p style={{ fontSize: 12, color: "var(--muted)" }}>
                  Analyzing {activeSnap.t_start.toFixed(1)}–{activeSnap.t_end.toFixed(1)} s
                </p>
              )}
              <textarea
                rows={2}
                placeholder="Ask a question or leave blank for window diagnosis..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                style={{ width: "100%", marginBottom: 8 }}
              />
              <button className="primary" onClick={askDiagnosis} disabled={!activeSnap}>
                Explain Evidence
              </button>
              {diagnosisText && (
                <pre style={{ whiteSpace: "pre-wrap", background: "var(--surface)", padding: 8, marginTop: 8, fontSize: 12 }}>
                  {diagnosisText}
                </pre>
              )}
            </div>

            <div className="card">
              <strong>Operator Feedback</strong>
              <textarea
                rows={2}
                placeholder="Enter correction, observation, or question..."
                value={feedbackText}
                onChange={(e) => setFeedbackText(e.target.value)}
                style={{ width: "100%", marginTop: 6, marginBottom: 8 }}
              />
              <div className="controls-row">
                <button className="secondary" onClick={() => sendFeedback("like")} disabled={!responseId}>Like</button>
                <button className="secondary" onClick={() => sendFeedback("dislike")} disabled={!responseId}>Dislike</button>
                <button className="primary" onClick={() => sendFeedback()} disabled={!responseId || !feedbackText.trim()}>
                  Submit Feedback
                </button>
              </div>
            </div>
          </aside>
        </main>
      )}

      {tab === "learning" && (
        <main style={{ padding: 16 }}>
          <div className="card">
            <h3>Review Queue & Provenance ({feedbackList.length} records)</h3>
            {feedbackList.length === 0 ? <p>No feedback records yet.</p> : (
              <ul>
                {feedbackList.map((f) => (
                  <li key={f.id}>[{f.origin}] <strong>{f.intent}</strong> ({f.review_state}) — {f.raw_text || f.vote}</li>
                ))}
              </ul>
            )}
          </div>
        </main>
      )}

      {tab === "experiments" && (
        <main style={{ padding: 16 }}>
          <div className="card">
            <h3>Registered Models & Candidates ({models.length})</h3>
            {models.length === 0 ? <p>No models registered yet.</p> : (
              <ul>
                {models.map((m) => (
                  <li key={m.id}>{m.id} · {m.role} · <strong>{m.lifecycle}</strong> · {m.quantization}</li>
                ))}
              </ul>
            )}
          </div>
        </main>
      )}

      <footer className="bottom-strip">
        <span>Episode: {episodeId || "None"}</span>
        <span>Status: {statusMsg}</span>
      </footer>
    </div>
  );
}
