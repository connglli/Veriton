// Minimal Compiler Explorer-style Veriton browser workbench.
import { parseArgString } from "./args";
import { EXAMPLES, type ToolName } from "./examples";
import { highlightMlir } from "./highlight";

declare const WORKER_FILE: string;

type VerdictKind =
  | "ready"
  | "running"
  | "verified"
  | "refuted"
  | "unknown"
  | "ok"
  | "error"
  | "stopped";

interface ActiveRun {
  id: number;
  tool: ToolName;
  tokens: string[];
  startedAt: number;
  timeoutSec: number;
}

interface RunOutput {
  exit: number;
  stdout: string;
  stderr: string;
  ms: number;
  runMs: number;
}

const STORAGE_SPLIT = "veriton.web.split";
const READY_MESSAGE = `// Ready.
//
// Write or paste Triton MLIR on the left, choose a tool and arguments above,
// and press Run (or Ctrl/Cmd + Enter).
//
// Runs locally in your browser via WebAssembly.`;

function must<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
}

const el = {
  wasmBadge: must<HTMLSpanElement>("wasm-badge"),
  workspace: must<HTMLElement>("workspace"),
  splitter: must<HTMLDivElement>("splitter"),

  examples: must<HTMLSelectElement>("examples"),
  lines: must<HTMLPreElement>("lines"),
  highlight: must<HTMLPreElement>("highlight"),
  editor: must<HTMLTextAreaElement>("ir"),
  editorHint: must<HTMLSpanElement>("editor-hint"),
  editorMetrics: must<HTMLSpanElement>("editor-metrics"),

  toolSelect: must<HTMLSelectElement>("tool"),
  argsInput: must<HTMLInputElement>("args"),
  timeoutSelect: must<HTMLSelectElement>("timeout"),
  runBtn: must<HTMLButtonElement>("run"),
  stopBtn: must<HTMLButtonElement>("stop"),

  statusBar: must<HTMLDivElement>("status"),
  verdictBadge: must<HTMLSpanElement>("verdict"),
  cmdPreview: must<HTMLElement>("cmd-preview"),
  elapsed: must<HTMLSpanElement>("elapsed"),
  output: must<HTMLPreElement>("output"),
};

let nextRunId = 0;
let activeRun: ActiveRun | null = null;
let wasmLoaded = false;
let wasmReadyLabel = "WASM Ready";
let worker: Worker | null = null;
let timeoutTimer: number | null = null;
let elapsedTimer: number | null = null;

function currentTool(): ToolName {
  return el.toolSelect.value as ToolName;
}

function renderEditor() {
  const text = el.editor.value;
  el.highlight.innerHTML = highlightMlir(text);
  const count = Math.max(1, text.split("\n").length);
  const nums: string[] = [];
  for (let i = 1; i <= count; i++) nums.push(String(i));
  el.lines.textContent = nums.join("\n");
  updateMetrics();
  syncScroll();
}

function updateMetrics() {
  const text = el.editor.value;
  const pos = el.editor.selectionStart ?? 0;
  const before = text.slice(0, pos);
  const line = before.split("\n").length;
  const col = pos - before.lastIndexOf("\n");
  const lines = text.length === 0 ? 0 : text.split("\n").length;
  el.editorMetrics.textContent = `Ln ${line}, Col ${col} · ${lines} lines`;
}

function syncScroll() {
  el.highlight.scrollTop = el.editor.scrollTop;
  el.highlight.scrollLeft = el.editor.scrollLeft;
  el.lines.scrollTop = el.editor.scrollTop;
}

function updateEditorHint() {
  const tool = currentTool();
  if (tool === "veriton-tv") {
    el.editorHint.textContent =
      "Define @src/@tgt, or enter a single function (runs Triton's default TTIR pipeline without --passes).";
  } else if (tool === "veriton-exec") {
    el.editorHint.textContent =
      "Symbolically execute Triton MLIR with Z3 (use --arg=<idx>=<val> to pin inputs).";
  } else {
    el.editorHint.textContent =
      "Zero-Z3 evaluator: check @src/@tgt, optimize a single program, or pass --eval with --arg=<idx>=<val>.";
  }
}

function isInfoOnlyArgs(tool: ToolName, tokens: string[]): boolean {
  return tokens.some(
    (t) =>
      t === "-h" ||
      t === "--help" ||
      t === "-help" ||
      t === "--help-hidden" ||
      t === "-help-hidden" ||
      t === "--help-list" ||
      t === "-help-list" ||
      t === "--help-list-hidden" ||
      t === "-help-list-hidden" ||
      t === "--version" ||
      t === "-version" ||
      (tool !== "veriton-exec" && (t === "--list-ops" || t === "-list-ops")),
  );
}

function isEvalSingleArgs(tokens: string[]): boolean {
  let enabled = false;
  for (const t of tokens) {
    if (t === "--eval" || t === "-eval") {
      enabled = true;
    } else if (t.startsWith("--eval=") || t.startsWith("-eval=")) {
      const val = t.slice(t.indexOf("=") + 1).toLowerCase();
      if (val === "true" || val === "1" || val === "") enabled = true;
      else if (val === "false" || val === "0") enabled = false;
    }
  }
  return enabled;
}

function buildInvocation(rawArgs: string): {
  tool: ToolName;
  tokens: string[];
  argv: string[];
  display: string;
  files: Record<string, string>;
  error?: string;
} {
  const tool = currentTool();
  const parsed = parseArgString(rawArgs);
  if (parsed.error) {
    return { tool, tokens: [], argv: [], display: "", files: {}, error: parsed.error };
  }

  const tokens = parsed.tokens;
  const files: Record<string, string> = {};
  const fileArgs: string[] = [];

  if (!isInfoOnlyArgs(tool, tokens)) {
    files["/work/input.mlir"] = el.editor.value;
    fileArgs.push("/work/input.mlir");
  }

  const argv = [tool, ...tokens, ...fileArgs];
  const display = [tool, ...tokens, ...fileArgs.map((p) => p.replace("/work/", ""))].join(" ");
  return { tool, tokens, argv, display, files };
}

function updateCommandPreview() {
  const inv = buildInvocation(el.argsInput.value);
  el.cmdPreview.textContent = inv.error ? inv.error : inv.display;
}

function setStatus(kind: VerdictKind, label: string, detail?: string) {
  el.statusBar.dataset.kind = kind;
  el.verdictBadge.textContent = label;
  if (detail !== undefined) el.elapsed.textContent = detail;
}

function setWasmBadge(stateName: "idle" | "loading" | "ready" | "error", text: string) {
  el.wasmBadge.dataset.state = stateName;
  el.wasmBadge.textContent = text;
}

function formatDuration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function renderFormattedOutput(stdout: string, stderr: string): void {
  const parts: string[] = [];
  if (stdout) parts.push(stdout);
  if (stderr) {
    if (parts.length > 0) parts.push("", "--- stderr ---");
    parts.push(stderr);
  }
  const combined = parts.join("\n") || "(no output)";
  const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  el.output.innerHTML = combined
    .split("\n")
    .map((line) => {
      const safe = esc(line);
      if (
        line.includes("Transformation seems to be correct!") ||
        line.includes("All checked AxisInfo facts are sound!") ||
        line.startsWith("DISAGREE_EQUAL") ||
        line.startsWith("Outcome: OK") ||
        line.includes("AXISINFO_CONCRETE_OK") ||
        line.startsWith("Status: UB-free")
      ) {
        return `<span class="out-pass">${safe}</span>`;
      }
      if (
        line.includes("Transformation doesn't verify!") ||
        line.startsWith("ERROR:") ||
        line.startsWith("VERITON_ERROR:") ||
        line.startsWith("EVAL_ERROR:") ||
        line.startsWith("EVAL_UNSUPPORTED:") ||
        line.startsWith("CONFIRMED_") ||
        line.startsWith("Status: Always UB") ||
        line.startsWith("Outcome: UB")
      ) {
        return `<span class="out-fail">${safe}</span>`;
      }
      if (
        line.startsWith("UNKNOWN:") ||
        line.startsWith("DISAGREE_SRC_UB:") ||
        line.startsWith("EVAL_BOUND_HIT") ||
        line.startsWith("EVAL_APPROX:") ||
        line.startsWith("Status: UB reachable") ||
        line.startsWith("Return poison: reachable")
      ) {
        return `<span class="out-warn">${safe}</span>`;
      }
      if (
        line.startsWith("----------------------------------------") ||
        line.startsWith("; === SMT query:") ||
        line === "--- stderr ---"
      ) {
        return `<span class="out-dim">${safe}</span>`;
      }
      return safe;
    })
    .join("\n");
}

function classifyVerdict(tool: ToolName, tokens: string[], out: RunOutput): [VerdictKind, string] {
  if (isInfoOnlyArgs(tool, tokens)) {
    return out.exit === 0 ? ["ok", "OK"] : ["error", `EXIT ${out.exit}`];
  }
  if (out.exit === 1 && !out.stdout.trim() && out.stderr.trim()) {
    return ["error", "ERROR"];
  }
  if (tool === "veriton-tv") {
    if (out.exit === 0) return ["verified", "VERIFIED"];
    if (out.exit === 1) return ["refuted", "REFUTED"];
    if (out.stdout.includes("UNKNOWN:") || /"status"\s*:\s*"unknown"/.test(out.stdout)) {
      return ["unknown", "UNKNOWN"];
    }
    return ["error", "ERROR"];
  }
  if (tool === "veriton-exec") {
    if (out.exit === 0) return ["ok", "DONE"];
    if (out.exit === 1) return ["refuted", "UB / POISON"];
    if (out.stdout.includes("UNKNOWN:")) return ["unknown", "UNKNOWN"];
    return ["error", "ERROR"];
  }
  if (out.exit === 0) return ["verified", "OK"];
  if (out.exit === 1) {
    return isEvalSingleArgs(tokens) ? ["refuted", "UB"] : ["refuted", "MISMATCH"];
  }
  if (out.exit === 3) return ["unknown", "UB"];
  if (out.stdout.includes("EVAL_BOUND_HIT") || out.stdout.includes("EVAL_APPROX")) {
    return ["unknown", "UNKNOWN"];
  }
  return ["error", "ERROR"];
}

function stopTimers() {
  if (timeoutTimer !== null) {
    window.clearTimeout(timeoutTimer);
    timeoutTimer = null;
  }
  if (elapsedTimer !== null) {
    window.clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function terminateWorker() {
  if (!worker) return;
  worker.terminate();
  worker = null;
  wasmLoaded = false;
  setWasmBadge("idle", "WASM Idle");
}

function finishRun() {
  stopTimers();
  activeRun = null;
  el.runBtn.disabled = false;
  el.stopBtn.disabled = true;
}

function ensureWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL(`./${WORKER_FILE}`, window.location.href), { type: "module" });

  worker.addEventListener("message", (event: MessageEvent) => {
    const msg = event.data;
    if (!msg) return;

    if (msg.type === "status") {
      if (msg.phase === "loading") {
        setWasmBadge("loading", "Downloading WASM…");
        setStatus("running", "LOADING", "Fetching veriton.wasm…");
      } else if (msg.phase === "compiling") {
        const mb = ((msg.downloadBytes ?? 0) / 1048576).toFixed(1);
        setWasmBadge("loading", `Compiling (${mb} MB)…`);
        setStatus("running", "COMPILING", `Decompressing ${mb} MB…`);
      } else if (msg.phase === "ready") {
        wasmLoaded = true;
        const mb = ((msg.downloadBytes ?? 0) / 1048576).toFixed(1);
        wasmReadyLabel = `WASM Ready (${mb} MB gz)`;
        setWasmBadge("ready", wasmReadyLabel);
      } else if (msg.phase === "running") {
        setStatus("running", "RUNNING");
        const cur = activeRun;
        if (cur && msg.id === cur.id && cur.timeoutSec > 0 && timeoutTimer === null) {
          timeoutTimer = window.setTimeout(() => {
            cancelActiveRun(`Wall timeout (${cur.timeoutSec}s)`);
          }, cur.timeoutSec * 1000);
        }
      }
      return;
    }

    const run = activeRun;
    if (!run || msg.id !== run.id) return;
    finishRun();

    if (msg.type === "error") {
      setWasmBadge("error", "WASM Error");
      setStatus("error", "ERROR", formatDuration(performance.now() - run.startedAt));
      renderFormattedOutput("", msg.message);
      return;
    }

    if (msg.type === "result") {
      if (wasmLoaded) setWasmBadge("ready", wasmReadyLabel);
      const out = msg as RunOutput;
      const [kind, label] = classifyVerdict(run.tool, run.tokens, out);
      setStatus(kind, label, `${formatDuration(out.runMs)} · exit ${out.exit}`);
      renderFormattedOutput(out.stdout, out.stderr);
    }
  });

  worker.addEventListener("error", (ev) => {
    finishRun();
    terminateWorker();
    setWasmBadge("error", "Worker Crashed");
    setStatus("error", "ERROR", "Worker error");
    renderFormattedOutput("", ev.message || "Unexpected Web Worker failure.");
  });

  return worker;
}

function cancelActiveRun(reason?: string) {
  if (!activeRun) return;
  finishRun();
  terminateWorker();
  if (reason) {
    setStatus("stopped", "STOPPED", reason);
    renderFormattedOutput("", `Execution terminated: ${reason}`);
  }
}

function runCurrent() {
  cancelActiveRun();

  const inv = buildInvocation(el.argsInput.value);
  if (inv.error) {
    setStatus("error", "ARGS ERROR", "Invalid quotes");
    renderFormattedOutput("", inv.error);
    return;
  }

  const timeoutSec = Number(el.timeoutSelect.value);
  const run: ActiveRun = {
    id: ++nextRunId,
    tool: inv.tool,
    tokens: inv.tokens,
    startedAt: performance.now(),
    timeoutSec: Number.isFinite(timeoutSec) && timeoutSec > 0 ? timeoutSec : 0,
  };
  activeRun = run;

  el.runBtn.disabled = true;
  el.stopBtn.disabled = false;
  el.cmdPreview.textContent = inv.display;
  setStatus("running", wasmLoaded ? "RUNNING" : "LOADING", "0.0 s");
  el.output.textContent = wasmLoaded
    ? "Running inside WebAssembly worker…"
    : "Downloading and compiling veriton.wasm (cached for subsequent runs)…";

  elapsedTimer = window.setInterval(() => {
    const secs = (performance.now() - run.startedAt) / 1000;
    el.elapsed.textContent = `${secs.toFixed(1)} s`;
  }, 100);

  ensureWorker().postMessage({
    type: "run",
    id: run.id,
    args: inv.argv,
    files: inv.files,
  });
}

function loadExample(id: string) {
  const ex = EXAMPLES.find((item) => item.id === id);
  if (!ex) return;
  cancelActiveRun();
  el.toolSelect.value = ex.tool;
  el.editor.value = ex.src;
  el.argsInput.value = ex.args;
  renderEditor();
  updateEditorHint();
  updateCommandPreview();
  setStatus("ready", "READY", "Ctrl/⌘ + Enter");
  el.output.textContent = READY_MESSAGE;
}

function initSplitter() {
  try {
    const saved = Number(localStorage.getItem(STORAGE_SPLIT));
    if (saved >= 25 && saved <= 75) {
      el.workspace.style.setProperty("--left", `${saved}%`);
    }
  } catch {
    // Ignore storage errors.
  }

  let dragging = false;
  const setPct = (pct: number) => {
    const clamped = Math.min(75, Math.max(25, Math.round(pct * 10) / 10));
    el.workspace.style.setProperty("--left", `${clamped}%`);
    el.splitter.setAttribute("aria-valuenow", String(Math.round(clamped)));
    try {
      localStorage.setItem(STORAGE_SPLIT, String(clamped));
    } catch {
      // Ignore storage errors.
    }
  };

  el.splitter.addEventListener("pointerdown", (e) => {
    dragging = true;
    el.splitter.setPointerCapture(e.pointerId);
    document.body.classList.add("resizing");
  });

  el.splitter.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const rect = el.workspace.getBoundingClientRect();
    if (rect.width > 0) setPct(((e.clientX - rect.left) / rect.width) * 100);
  });

  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    document.body.classList.remove("resizing");
  };
  el.splitter.addEventListener("pointerup", endDrag);
  el.splitter.addEventListener("pointercancel", endDrag);

  el.splitter.addEventListener("keydown", (e) => {
    const cur = Number(el.splitter.getAttribute("aria-valuenow") || "50");
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setPct(cur - 3);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setPct(cur + 3);
    }
  });
}

function wireEvents() {
  for (const ex of EXAMPLES) {
    const opt = document.createElement("option");
    opt.value = ex.id;
    opt.textContent = ex.label;
    el.examples.appendChild(opt);
  }
  el.examples.addEventListener("change", () => {
    if (el.examples.value) loadExample(el.examples.value);
  });

  el.toolSelect.addEventListener("change", () => {
    el.examples.value = "";
    updateEditorHint();
    updateCommandPreview();
  });

  el.editor.addEventListener("input", () => {
    el.examples.value = "";
    renderEditor();
  });
  el.editor.addEventListener("scroll", syncScroll);
  el.editor.addEventListener("keyup", updateMetrics);
  el.editor.addEventListener("click", updateMetrics);

  el.editor.addEventListener("keydown", (e) => {
    if (e.key === "Tab") {
      e.preventDefault();
      const start = el.editor.selectionStart;
      const end = el.editor.selectionEnd;
      const val = el.editor.value;
      el.editor.value = `${val.slice(0, start)}  ${val.slice(end)}`;
      el.editor.selectionStart = el.editor.selectionEnd = start + 2;
      el.examples.value = "";
      renderEditor();
    }
  });

  el.argsInput.addEventListener("input", updateCommandPreview);
  el.argsInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      runCurrent();
    }
  });

  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runCurrent();
    }
  });

  el.runBtn.addEventListener("click", runCurrent);
  el.stopBtn.addEventListener("click", () => cancelActiveRun("Stopped by user"));
}

initSplitter();
wireEvents();
el.examples.value = EXAMPLES[0].id;
loadExample(EXAMPLES[0].id);
