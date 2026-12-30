#!/usr/bin/env node
// End-to-end headless Chrome test against a local Python http.server serving web/dist/.

import { spawn } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const testDir = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(testDir, "..");
const distDir = join(webRoot, "dist");
const chromeBin = process.env.CHROME_BIN || "/usr/bin/google-chrome";

function getFreePort() {
  return new Promise((resolvePort, rejectPort) => {
    const srv = createServer();
    srv.unref();
    srv.on("error", rejectPort);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const chosen = typeof addr === "object" && addr ? addr.port : 0;
      srv.close((err) => (err ? rejectPort(err) : resolvePort(chosen)));
    });
  });
}

const port = process.env.WEB_TEST_PORT ? Number(process.env.WEB_TEST_PORT) : await getFreePort();
const url = `http://127.0.0.1:${port}/`;

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitForHttp(targetUrl, serverProc, timeoutMs = 10000) {
  let serverExit = null;
  serverProc.once("exit", (code, sig) => {
    serverExit = `http.server exited early (code=${code}, signal=${sig})`;
  });
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (serverExit) throw new Error(serverExit);
    try {
      const resp = await fetch(targetUrl);
      if (resp.ok) return;
    } catch {
      // Retry until server binds.
    }
    await sleep(100);
  }
  throw new Error(`Timed out waiting for ${targetUrl}`);
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.ready = new Promise((resolveReady, rejectReady) => {
      this.ws.addEventListener("open", resolveReady, { once: true });
      this.ws.addEventListener("error", rejectReady, { once: true });
    });
    this.ws.addEventListener("message", (event) => {
      const msg = JSON.parse(String(event.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve: res, reject: rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      }
    });
  }

  async send(method, params = {}) {
    await this.ready;
    const id = this.nextId++;
    return new Promise((resolveSend, rejectSend) => {
      this.pending.set(id, { resolve: resolveSend, reject: rejectSend });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Page JS error: ${res.exceptionDetails.text}`);
    }
    return res.result?.value;
  }

  close() {
    this.ws.close();
  }
}

async function waitForVerdict(cdp, expectedKinds, timeoutMs = 90000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const state = await cdp.eval(`(() => ({
      kind: document.getElementById('status')?.dataset.kind || '',
      verdict: document.getElementById('verdict')?.textContent || '',
      output: document.getElementById('output')?.textContent || '',
      wasm: document.getElementById('wasm-badge')?.textContent || '',
    }))()`);
    if (expectedKinds.includes(state.kind)) return state;
    if (state.kind === "error" && !expectedKinds.includes("error")) {
      throw new Error(`Unexpected ERROR verdict:\n${state.output}`);
    }
    await sleep(250);
  }
  throw new Error(`Timed out waiting for verdict in ${expectedKinds.join("/")}`);
}

let server = null;
let chrome = null;
let cdp = null;
let userDataDir = null;
try {
  userDataDir = await mkdtemp(join(tmpdir(), "veriton-chrome-"));
  server = spawn("python3", ["-m", "http.server", String(port), "--bind", "127.0.0.1", "--directory", distDir], {
    stdio: "ignore",
  });

  chrome = spawn(
    chromeBin,
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-gpu",
      `--user-data-dir=${userDataDir}`,
      "--remote-debugging-port=0",
      "--window-size=1440,900",
      "about:blank",
    ],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  await waitForHttp(url, server);

  const wsUrl = await new Promise((resolveWs, rejectWs) => {
    let stderrBuf = "";
    const timer = setTimeout(() => rejectWs(new Error(`Chrome startup timed out:\n${stderrBuf}`)), 15000);
    chrome.stderr.on("data", (chunk) => {
      stderrBuf += chunk.toString();
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolveWs(m[1]);
      }
    });
    chrome.once("exit", (code) => {
      clearTimeout(timer);
      rejectWs(new Error(`Chrome exited early (${code}):\n${stderrBuf}`));
    });
  });

  const browserWs = new URL(wsUrl);
  const targets = await (await fetch(`http://${browserWs.host}/json/list`)).json();
  const pageTarget = targets.find((t) => t.type === "page");
  if (!pageTarget) throw new Error("No Chrome page target found");

  cdp = new CdpClient(pageTarget.webSocketDebuggerUrl);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width: 1440,
    height: 900,
    deviceScaleFactor: 1,
    mobile: false,
  });

  await cdp.send("Page.navigate", { url });
  const domDeadline = Date.now() + 15000;
  let domReady = false;
  while (Date.now() < domDeadline) {
    const ready = await cdp.eval(
      `Boolean(document.getElementById('run') && (document.getElementById('examples')?.options.length || 0) > 1)`,
    );
    if (ready) {
      domReady = true;
      break;
    }
    await sleep(100);
  }
  if (!domReady) {
    throw new Error("Timed out waiting for app.js to populate #examples");
  }

  // 1. Default example: verified tensor add commutativity
  await cdp.eval(`document.getElementById('run').click()`);
  const s1 = await waitForVerdict(cdp, ["verified"]);
  if (!s1.output.includes("Transformation seems to be correct!")) {
    throw new Error(`Expected verified output, got:\n${s1.output}`);
  }
  console.log("BROWSER PASS 1: default veriton-tv verified (" + s1.wasm + ")");

  // Save desktop screenshot for visual inspection.
  await mkdir(join(webRoot, "build"), { recursive: true });
  const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
  await writeFile(join(webRoot, "build", "preview.png"), Buffer.from(shot.data, "base64"));

  // 2. Refuted counterexample example
  await cdp.eval(`(() => {
    const sel = document.getElementById('examples');
    sel.value = 'tv-shift-bug';
    sel.dispatchEvent(new Event('change'));
    document.getElementById('run').click();
  })()`);
  const s2 = await waitForVerdict(cdp, ["refuted"]);
  if (!s2.output.includes("Transformation doesn't verify!")) {
    throw new Error(`Expected refuted output, got:\n${s2.output}`);
  }
  console.log("BROWSER PASS 2: veriton-tv refuted counterexample");

  // 3. Pass verification (--passes=triton-combine)
  await cdp.eval(`(() => {
    const sel = document.getElementById('examples');
    sel.value = 'tv-passes-combine';
    sel.dispatchEvent(new Event('change'));
    document.getElementById('run').click();
  })()`);
  const s3 = await waitForVerdict(cdp, ["verified"]);
  if (!s3.output.includes("Transformation seems to be correct!")) {
    throw new Error(`Expected pass verification, got:\n${s3.output}`);
  }
  console.log("BROWSER PASS 3: veriton-tv --passes=triton-combine verified");

  // 4. Switch tool directly on RHS to veriton-exec and run example
  await cdp.eval(`(() => {
    const sel = document.getElementById('examples');
    sel.value = 'exec-div-ub';
    sel.dispatchEvent(new Event('change'));
    if (document.getElementById('tool').value !== 'veriton-exec') {
      throw new Error('RHS tool select did not sync to veriton-exec');
    }
    document.getElementById('run').click();
  })()`);
  const s4 = await waitForVerdict(cdp, ["refuted"]);
  if (!s4.output.includes("Status: UB reachable")) {
    throw new Error(`Expected veriton-exec UB reachable, got:\n${s4.output}`);
  }
  console.log("BROWSER PASS 4: veriton-exec UB witness found");

  // 5. Switch tool on RHS to veriton-eval
  await cdp.eval(`(() => {
    const sel = document.getElementById('examples');
    sel.value = 'eval-concrete';
    sel.dispatchEvent(new Event('change'));
    if (document.getElementById('tool').value !== 'veriton-eval') {
      throw new Error('RHS tool select did not sync to veriton-eval');
    }
    document.getElementById('run').click();
  })()`);
  const s5 = await waitForVerdict(cdp, ["verified"]);
  if (!s5.output.includes("0x157")) {
    throw new Error(`Expected veriton-eval result 0x157 (343), got:\n${s5.output}`);
  }
  console.log("BROWSER PASS 5: veriton-eval concrete result 0x157");

  // 6. Unknown CLI flag classifies as ERROR rather than REFUTED
  await cdp.eval(`(() => {
    const args = document.getElementById('args');
    args.value = '--definitely-unknown-flag';
    args.dispatchEvent(new Event('input'));
    document.getElementById('run').click();
  })()`);
  const s6 = await waitForVerdict(cdp, ["error"]);
  if (s6.verdict !== "ERROR") {
    throw new Error(`Expected ERROR verdict for unknown flag, got ${s6.verdict}:\n${s6.output}`);
  }
  console.log("BROWSER PASS 6: unknown CLI flag classified as ERROR");

  console.log("All 6 browser end-to-end checks passed!");
} finally {
  if (cdp) cdp.close();
  if (chrome) {
    const exited =
      chrome.exitCode !== null
        ? Promise.resolve()
        : new Promise((resolveExit) => chrome.once("exit", resolveExit));
    chrome.kill("SIGTERM");
    await Promise.race([exited, sleep(3000)]);
    if (chrome.exitCode === null) chrome.kill("SIGKILL");
  }
  if (server) server.kill("SIGTERM");
  if (userDataDir) {
    await rm(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}
