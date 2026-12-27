"use client";

import { ChangeEvent, DragEvent, FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import Image from "next/image";

const API = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

type Detection = { label: string; confidence: number; bounding_box: { x_min: number; y_min: number; x_max: number; y_max: number } };
type Analysis = { id: string; created_at: string; image: { width: number; height: number }; detections: Detection[]; object_counts: Record<string, number>; summary: string; summary_note: string | null; processing_time_ms: number };
type ServiceStatus = "ready" | "configured" | "not_configured" | "unavailable";
type Health = { status: "ready" | "degraded"; services: Record<string, ServiceStatus>; models: { computer_vision: string | null; llm: string } };
type Metrics = { total_analyses: number; average_processing_time_ms: number | null; max_processing_time_ms: number | null };
type History = { items: Analysis[]; total: number; limit: number; offset: number };
type FollowUpTurn = { id: number; analysis_id: string; created_at: string; question: string; answer: string };

function formatTime(value: string) {
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
}

function formatSummary(analysis: Analysis) {
  if (!/bounding\s+boxes?|coordinates/i.test(analysis.summary)) return analysis.summary;
  const plural: Record<string, string> = { person: "people", mouse: "mice" };
  const counts = Object.entries(analysis.object_counts)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([label, count]) => `${count} ${count === 1 ? label : plural[label] ?? `${label}s`}`);
  if (counts.length === 0) return "The detector did not report any supported objects.";
  return `The detector reported ${counts.join(", ")}. These are model detections; crowded or overlapping objects can be missed or counted more than once.`;
}

function formatFollowUpAnswer(turn: FollowUpTurn, analysis: Analysis) {
  if (
    /\b(mountains?|hills?|landscape|rivers?|streams?|lakes?|oceans?|seas?|waterfalls?)\b/i.test(turn.question)
    && /no animal-labeled detections/i.test(turn.answer)
    && !/rivers and other scenery/i.test(turn.answer)
  ) return `${turn.answer} Rivers and other scenery are not supported detector labels, so these results cannot confirm whether those features are visible.`;

  const asksPersonPresence = /\b(is there|are there|any|do you see|can you see)\b/i.test(turn.question)
    && /\b(person|people|persons)\b/i.test(turn.question)
    && /cannot determine/i.test(turn.answer);
  if (asksPersonPresence) {
    const count = analysis.object_counts.person ?? 0;
    return count
      ? `The detector recorded ${count} person detection${count === 1 ? "" : "s"}. This is a model estimate.`
      : "No person-labeled detections were found in the saved results; the detector may miss objects.";
  }

  const asksForObjectList = /\b(?:what|which|list|show|name)\s+(?:objects?|items?|labels?)\b/i.test(turn.question)
    || /\bwhat (?:was|were) detected\b/i.test(turn.question);
  if (
    asksForObjectList
    && /^The detector recorded \d+ object detections across \d+ labels\./i.test(turn.answer)
  ) return formatSummary(analysis);

  const asksPersonCount = /\b(how many|count|number of)\b/i.test(turn.question)
    && /\b(people|persons?|human beings)\b/i.test(turn.question);
  if (asksPersonCount && /^The detector recorded \d+ person detections?\./i.test(turn.answer)) {
    const count = analysis.object_counts.person ?? 0;
    return `The detector recorded ${count} person detection${count === 1 ? "" : "s"}. This is a model estimate; overlapping people can be missed or duplicated.`;
  }

  const asksAboutAnimals = /\b(animals?|pets?|wildlife)\b/i.test(turn.question);
  const asksAboutScene = /\b(image|picture|scene|students?|class|classroom|meeting|hall)\b|look like/i.test(turn.question);
  if (
    (!asksAboutAnimals && !asksAboutScene)
    || !/^The detector recorded \d+ object detections across \d+ labels\./i.test(turn.answer)
  ) return turn.answer;

  const common = Object.entries(analysis.object_counts)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 3)
    .map(([label, count]) => `${count} ${label} detection${count === 1 ? "" : "s"}`);
  const parts = [];
  if (asksAboutScene && common.length) {
    parts.push(`The detector reported ${common.join(", ")}. Its labels cannot confirm the people's roles or whether the setting is a classroom or hall.`);
  }
  if (asksAboutAnimals) {
    const animalLabels = new Set(["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]);
    const animalCount = Object.entries(analysis.object_counts).reduce((sum, [label, count]) => sum + (animalLabels.has(label) ? count : 0), 0);
    parts.push(animalCount
      ? `It reported ${animalCount} animal detections, which may include misses or duplicates.`
      : "It reported no animal-labeled detections; that does not prove there were no animals in the image.");
  }
  return parts.join(" ") || turn.answer;
}

function StatusPill({ status }: { status: ServiceStatus }) {
  const label: Record<ServiceStatus, string> = { ready: "Ready", configured: "Model found", not_configured: "Model missing", unavailable: "Unavailable" };
  return <span className={`status-pill ${status}`}><i />{label[status]}</span>;
}

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [history, setHistory] = useState<History | null>(null);
  const [selected, setSelected] = useState<Analysis | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loadingMore, setLoadingMore] = useState(false);
  const [followUps, setFollowUps] = useState<FollowUpTurn[]>([]);
  const [questionDraft, setQuestionDraft] = useState("");
  const [asking, setAsking] = useState(false);
  const [questionError, setQuestionError] = useState("");
  const [activeSection, setActiveSection] = useState("overview");
  const selectedAnalysisId = selected?.id;
  const llmReady = health?.services.llm === "ready";

  const refresh = useCallback(async () => {
    try {
      const [healthResponse, metricsResponse, historyResponse] = await Promise.all([
        fetch(`${API}/health`, { cache: "no-store" }),
        fetch(`${API}/metrics`, { cache: "no-store" }),
        fetch(`${API}/analyses?limit=12&offset=0`, { cache: "no-store" }),
      ]);
      if (!healthResponse.ok || !metricsResponse.ok || !historyResponse.ok) throw new Error("The API returned an error.");
      const [healthData, metricsData, historyData] = await Promise.all([healthResponse.json(), metricsResponse.json(), historyResponse.json()]);
      setHealth(healthData);
      setMetrics(metricsData);
      setHistory(historyData);
    } catch {
      setHealth(null);
      setError("Can’t reach the API. Start the backend at 127.0.0.1:8000 and refresh.");
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    const timer = window.setInterval(async () => {
      try {
        const response = await fetch(`${API}/health`, { cache: "no-store" });
        if (response.ok) setHealth(await response.json());
      } catch {
        // Keep the last known service state visible during brief network interruptions.
      }
    }, 15000);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  useEffect(() => {
    if (!selectedAnalysisId) {
      setFollowUps([]);
      return;
    }
    const controller = new AbortController();
    setFollowUps([]);
    setQuestionError("");
    fetch(`${API}/analyses/${selectedAnalysisId}/questions`, { signal: controller.signal, cache: "no-store" })
      .then((response) => {
        if (!response.ok) throw new Error("Could not load follow-up questions.");
        return response.json();
      })
      .then((turns: FollowUpTurn[]) => setFollowUps(turns))
      .catch((cause: unknown) => {
        if (cause instanceof DOMException && cause.name === "AbortError") return;
        setQuestionError(cause instanceof Error ? cause.message : "Could not load follow-up questions.");
      });
    return () => controller.abort();
  }, [selectedAnalysisId]);

  const setChosenFile = (next: File | undefined) => {
    if (!next) return;
    if (!new Set(["image/jpeg", "image/png"]).has(next.type)) {
      setError("Choose a JPG or PNG image.");
      return;
    }
    if (next.size > 10 * 1024 * 1024) {
      setError("This image is larger than the 10 MB upload limit.");
      return;
    }
    setError("");
    setNotice("");
    setSelected(null);
    setFile(next);
    setPreview(URL.createObjectURL(next));
  };

  const upload = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!file) return;
    setBusy(true);
    setError("");
    setNotice("");
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch(`${API}/analyses`, { method: "POST", body: form });
      const result = await response.json();
      if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Analysis failed. Check model and service status.");
      setSelected(result);
      setNotice("Analysis complete. Result saved to local history.");
      await refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Analysis failed.");
    } finally {
      setBusy(false);
    }
  };

  const loadMore = async () => {
    if (!history || loadingMore) return;
    setLoadingMore(true);
    setError("");
    try {
      const offset = history.items.length;
      const response = await fetch(`${API}/analyses?limit=12&offset=${offset}`, { cache: "no-store" });
      if (!response.ok) throw new Error("Could not load more analyses.");
      const page: History = await response.json();
      setHistory((current) => current ? { ...page, items: [...current.items, ...page.items] } : page);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load more analyses.");
    } finally {
      setLoadingMore(false);
    }
  };

  const askQuestion = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const question = questionDraft.trim();
    if (!selected || !question || asking) return;
    setAsking(true);
    setQuestionError("");
    try {
      const response = await fetch(`${API}/analyses/${selected.id}/questions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(typeof result.detail === "string" ? result.detail : "Could not answer this question.");
      }
      setFollowUps((current) => [...current, result as FollowUpTurn]);
      setQuestionDraft("");
    } catch (cause) {
      setQuestionError(cause instanceof Error ? cause.message : "Could not answer this question.");
    } finally {
      setAsking(false);
    }
  };

  const onDrop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragging(false);
    setChosenFile(event.dataTransfer.files[0]);
  };
  const onInput = (event: ChangeEvent<HTMLInputElement>) => setChosenFile(event.target.files?.[0]);
  const totalObjects = useMemo(() => selected ? Object.values(selected.object_counts).reduce((sum, count) => sum + count, 0) : 0, [selected]);

  return (
    <div className="app-frame">
      <aside className="sidebar" aria-label="Workspace navigation">
        <a className="brand" href="#overview" aria-label="Local AI Platform home"><span className="brand-mark">✧</span><span>Local<span className="brand-light">  AI Platform</span></span></a>
        <div className="sidebar-caption">WORKSPACE</div>
        <nav className="sidebar-nav">
          <a className={`nav-link ${activeSection === "overview" ? "active" : ""}`} href="#overview" onClick={() => setActiveSection("overview")}><span className="nav-icon">◫</span>Overview</a>
          <a className={`nav-link ${activeSection === "analysis" ? "active" : ""}`} href="#analysis" onClick={() => setActiveSection("analysis")}><span className="nav-icon">⌁</span>New analysis</a>
          <a className={`nav-link ${activeSection === "history" ? "active" : ""}`} href="#history" onClick={() => setActiveSection("history")}><span className="nav-icon">◷</span>History</a>
          <a className={`nav-link ${activeSection === "activity" ? "active" : ""}`} href="#activity" onClick={() => setActiveSection("activity")}><span className="nav-icon">▥</span>Activity</a>
          <a className={`nav-link ${activeSection === "models" ? "active" : ""}`} href="#models" onClick={() => setActiveSection("models")}><span className="nav-icon">⬡</span>Models &amp; services</a>
          <a className={`nav-link ${activeSection === "api-docs" ? "active" : ""}`} href={`${API}/docs`} target="_blank" rel="noreferrer" onClick={() => setActiveSection("api-docs")}><span className="nav-icon">↗</span>API docs</a>
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-health"><span className="sidebar-health-icon">◉</span><div><strong>{health?.status === "ready" ? "All systems ready" : health ? "Services need attention" : "Connecting"}</strong><small>Running on this machine</small></div><span className={`sidebar-health-dot ${health?.status ?? "offline"}`} /></div>
        <div className="sidebar-foot"><span className="privacy-dot" /> PRIVATE WORKSPACE <span>v0.1</span></div>
      </aside>

      <main className="shell">
        <header className="topbar">
          <div className="workspace-label"><span className="workspace-label-icon">◈</span><div><strong>AI workspace</strong><small>Vision intelligence</small></div></div>
          <div className="top-meta"><span className="privacy-dot" /> LOCAL PROCESSING <span className="meta-divider" /> PRIVATE BY DESIGN</div>
          <div className="top-actions"><button className="refresh-button" onClick={() => void refresh()} aria-label="Refresh dashboard">↻</button><a className="docs-link" href={`${API}/docs`} target="_blank" rel="noreferrer">API DOCS <span>↗</span></a></div>
        </header>

        <div className="dashboard-content">
          <section className="hero" id="overview">
            <div className="hero-copy"><div className="eyebrow"><span className="eyebrow-line" /> LOCAL INTELLIGENCE / 001</div><h1>Intelligence,<br /><em>within reach.</em></h1><p>Detect what’s in your images, explore the results, and ask grounded questions—all from your private local workspace.</p><div className="hero-foot"><span className="hero-spark">✳</span> COMPUTER VISION + PRIVATE LANGUAGE MODEL</div></div>
            <div className="hero-art" aria-hidden="true"><div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" /><div className="art-core"><span>◉</span></div><div className="art-scan scan-a" /><div className="art-scan scan-b" /><div className="art-coordinate coord-a">LOCAL INFERENCE</div><div className="art-coordinate coord-b">VISION / 01</div><div className="art-cross cross-a">+</div><div className="art-cross cross-b">+</div></div>
          </section>

          <section className="overview-section" aria-labelledby="overview-title">
            <div className="section-heading"><div><div className="section-index">SYSTEM OVERVIEW</div><h2 id="overview-title">Workspace at a glance</h2></div><span className="updated-label"><span className="pulse" /> LIVE STATUS</span></div>
            <div className="overview-grid">
              <article className="overview-card"><span className="overview-card-label">TOTAL ANALYSES</span><div className="overview-card-value">{metrics?.total_analyses ?? "—"}<span className="overview-card-icon">▧</span></div><small>Saved in your local workspace</small></article>
              <article className="overview-card"><span className="overview-card-label">AVG. PROCESSING</span><div className="overview-card-value">{metrics?.average_processing_time_ms == null ? "—" : `${(metrics.average_processing_time_ms / 1000).toFixed(1)}s`}<span className="overview-card-icon">◷</span></div><small>Per completed analysis</small></article>
              <article className="overview-card"><span className="overview-card-label">PEAK PROCESSING</span><div className="overview-card-value">{metrics?.max_processing_time_ms == null ? "—" : `${(metrics.max_processing_time_ms / 1000).toFixed(1)}s`}<span className="overview-card-icon">⌁</span></div><small>Longest analysis time</small></article>
              <article className="overview-card"><span className="overview-card-label">PLATFORM STATUS</span><div className="overview-card-status"><span className={`platform-pill ${health?.status ?? "offline"}`}><i />{health?.status === "ready" ? "Operational" : health ? "Attention needed" : "Connecting"}</span></div><small>Local services overview</small></article>
            </div>
          </section>

          <section className="panel models-panel" id="models" aria-labelledby="models-title">
            <div className="panel-heading"><div><div className="section-index">SYSTEM / MODELS</div><h2 id="models-title">Models &amp; services</h2></div><span className="panel-caption">LOCAL INFERENCE STACK</span></div>
            <div className="services-grid">
              <article className="service-card"><div className="service-card-icon api-icon">⌘</div><div className="service-card-main"><div className="service-card-heading"><h3>Platform API</h3>{health ? <StatusPill status={health.services.api} /> : <StatusPill status="unavailable" />}</div><p>Local endpoints for image analysis, saved history, and metrics.</p><span className="service-model">FastAPI · localhost:8000</span></div></article>
              <article className="service-card"><div className="service-card-icon vision-icon">◉</div><div className="service-card-main"><div className="service-card-heading"><h3>Computer vision</h3>{health ? <StatusPill status={health.services.computer_vision} /> : <StatusPill status="unavailable" />}</div><p>Detects supported objects and reports labels, confidence, and locations.</p><span className="service-model">{health?.models.computer_vision ?? "YOLO weights not configured"}</span></div></article>
              <article className="service-card"><div className="service-card-icon llm-icon">✧</div><div className="service-card-main"><div className="service-card-heading"><h3>Language model</h3>{health ? <StatusPill status={health.services.llm} /> : <StatusPill status="unavailable" />}</div><p>Writes detection-grounded summaries and answers follow-up questions.</p><span className="service-model">Ollama · {health?.models.llm ?? "checking model"}</span></div></article>
            </div>
          </section>

          <div className="analysis-row">
            <section className="panel analysis-panel" id="analysis">
              <div className="panel-heading"><div><div className="section-index">01 / INPUT</div><h2>New analysis</h2></div><span className="panel-caption">JPG · PNG / MAX 10 MB</span></div>
              <form onSubmit={upload}>
                <label className={`dropzone ${dragging ? "dragging" : ""} ${preview ? "has-preview" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
                  <input type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" onChange={onInput} />
                  {preview ? <><Image className="preview-image" src={preview} alt="Selected upload preview" fill unoptimized sizes="(max-width: 600px) 100vw, 600px" /><span className="preview-overlay"><span className="upload-icon">↗</span><strong>{file?.name}</strong><small>Click or drop to replace</small></span></> : <span className="drop-content"><span className="upload-icon">↗</span><strong>Drop an image to begin</strong><small>or <u>browse your files</u></small></span>}
                  <span className="drop-corner corner-tl" /><span className="drop-corner corner-br" />
                </label>
                <div className="upload-actions"><span className="upload-hint"><span className="tiny-lock">◈</span> Processed locally · never uploaded to a cloud</span><button className="analyze-button" disabled={!file || busy}>{busy ? <><span className="button-spinner" /> Analyzing</> : <>Analyze image <span>↗</span></>}</button></div>
              </form>
              {error && <div className="message error-message" role="alert"><span>!</span>{error}</div>}{notice && <div className="message success-message" role="status"><span>✓</span>{notice}</div>}
            </section>

            <section className="panel result-panel" aria-labelledby="result-title">
              <div className="panel-heading"><div><div className="section-index">02 / RESULT</div><h2 id="result-title">Current analysis</h2></div>{selected && <span className="panel-caption">{selected.processing_time_ms.toFixed(0)} MS</span>}</div>
              {selected ? <>
                <div className="result-card"><div className="result-topline"><span className="result-source">DETECTOR SUMMARY</span><span className="result-time">{selected.created_at ? formatTime(selected.created_at) : "Just now"}</span></div><p className="summary">{formatSummary(selected)}</p>{selected.summary_note && <div className="message warning-message" role="status"><span>i</span>{selected.summary_note}</div>}<p className="accuracy-note">Object counts are detector estimates. Small or overlapping people may be missed.</p><div className="result-stats"><div><strong>{totalObjects}</strong><span>DETECTIONS</span></div><div><strong>{selected.image.width}<small> × </small>{selected.image.height}</strong><span>IMAGE SIZE</span></div><div><strong>{Object.keys(selected.object_counts).length}</strong><span>OBJECT TYPES</span></div></div>{selected.detections.length > 0 && <div className="detected-list">{Object.entries(selected.object_counts).map(([label, count]) => <span className="object-chip" key={label}>{label}<b>{count}</b></span>)}</div>}</div>
                <section className="followup-panel" aria-labelledby="followup-title">
                  <div className="followup-heading"><div><div className="section-index">03 / FOLLOW-UP</div><h3 id="followup-title">Ask about this analysis</h3></div><span className={`followup-local ${llmReady ? "ready" : health?.services.llm === "not_configured" ? "loading" : "offline"}`}>{llmReady ? "LOCAL MODEL READY" : health?.services.llm === "not_configured" ? "MODEL LOADING" : "MODEL OFFLINE"}</span></div>
                  <p className="followup-note">{llmReady ? "Answers are grounded in the detector’s labels, counts, confidence, and boxes. The image itself is not sent to Ollama." : health?.services.llm === "not_configured" ? "The local model is still downloading. You can draft a question; Ask enables when Ollama reports ready." : "Ollama is unavailable. You can draft a question while it starts."}</p>
                  {followUps.length > 0 && <div className="followup-thread" aria-live="polite">{followUps.map((turn) => <article className="followup-turn" key={turn.id}><p className="followup-question">{turn.question}</p><p className="followup-answer">{formatFollowUpAnswer(turn, selected)}</p><time dateTime={turn.created_at}>{formatTime(turn.created_at)}</time></article>)}</div>}
                  {questionError && <div className="message error-message" role="alert"><span>!</span>{questionError}</div>}
                  <form className="question-form" onSubmit={askQuestion}><label htmlFor="analysis-question">Your question</label><textarea id="analysis-question" maxLength={1000} rows={2} placeholder="Ask about detected objects and counts…" value={questionDraft} onChange={(event) => setQuestionDraft(event.target.value)} /><div className="question-actions"><span>{questionDraft.length}/1000</span><button className="analyze-button" title={!llmReady ? "Available when the local model is ready" : undefined} disabled={!llmReady || !questionDraft.trim() || asking}>{asking ? <><span className="button-spinner" /> Thinking</> : <>Ask question <span>↗</span></>}</button></div></form>
                </section>
              </> : <div className="result-empty"><span className="empty-icon">◉</span><strong>Your result will appear here</strong><p>Choose an image and run an analysis. The saved detections and grounded follow-up thread will stay together in this panel.</p></div>}
            </section>
          </div>

          <section className="panel history-panel" id="history">
            <div className="panel-heading"><div><div className="section-index">04 / HISTORY</div><h2>Recent analyses</h2></div><span className="panel-caption">{history?.total ?? "—"} SAVED</span></div>
            {history?.items.length ? <div className="history-list">{history.items.map((item, index) => <button className={`history-row ${selected?.id === item.id ? "active" : ""}`} key={item.id} onClick={() => { setSelected(item); setFile(null); setPreview(""); setNotice(""); }}><span className="history-number">{String(index + 1).padStart(2, "0")}</span><span className="history-info"><strong>{Object.entries(item.object_counts).length ? Object.entries(item.object_counts).map(([label, count]) => `${count} ${label}${count === 1 ? "" : "s"}`).join(", ") : "No supported objects"}</strong><small>{formatTime(item.created_at)} <i>·</i> {item.image.width} × {item.image.height}</small></span><span className="history-time">{item.processing_time_ms.toFixed(0)}<small>ms</small></span><span className="history-arrow">↗</span></button>)}</div> : <div className="empty-history"><span className="empty-icon">⌁</span><strong>Your workspace starts here</strong><p>Completed analyses will appear here, stored only on this machine.</p></div>}
            {history && history.total > history.items.length && <div className="history-footer"><span>Showing {history.items.length} of {history.total} results</span><button className="load-more" disabled={loadingMore} onClick={() => void loadMore()}>{loadingMore ? "Loading…" : "Load more"} <span>↓</span></button></div>}
          </section>

          <footer className="footer" id="activity"><span>LOCAL AI PLATFORM <b>·</b> VISION STUDIO</span><span>IMAGES STAY ON YOUR DEVICE <span className="footer-mark">✳</span></span><span>BUILD 0.1.0</span></footer>
        </div>
      </main>
    </div>
  );
}
