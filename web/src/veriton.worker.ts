// Web Worker that loads, caches, and invokes veriton.wasm cleanly per run.
import { invoke } from "./wasm.mjs";

declare const VERITON_ASSETS: { glue: string; wasm: string };

interface RunRequest {
  type: "run";
  id: number;
  args: string[];
  files: Record<string, string>;
}

type CreateFn = (options: Record<string, unknown>) => Promise<unknown>;

let cached: Promise<{ create: CreateFn; module: WebAssembly.Module; wasmBytes: number }> | null =
  null;

async function decompressGzip(bytes: Uint8Array): Promise<ArrayBuffer> {
  const stream = new Response(bytes).body?.pipeThrough(new DecompressionStream("gzip"));
  if (!stream) {
    throw new Error("Browser does not support DecompressionStream('gzip').");
  }
  return new Response(stream).arrayBuffer();
}

async function loadRuntime() {
  self.postMessage({ type: "status", phase: "loading" });

  const glueUrl = new URL(`./${VERITON_ASSETS.glue}`, self.location.href).href;
  const wasmUrl = new URL(`./${VERITON_ASSETS.wasm}`, self.location.href).href;

  const [glueMod, wasmResp] = await Promise.all([import(glueUrl), fetch(wasmUrl)]);
  if (!wasmResp.ok) {
    throw new Error(`Failed to fetch ${VERITON_ASSETS.wasm}: HTTP ${wasmResp.status}`);
  }

  const compressed = new Uint8Array(await wasmResp.arrayBuffer());
  self.postMessage({
    type: "status",
    phase: "compiling",
    downloadBytes: compressed.byteLength,
  });

  const rawWasm = await decompressGzip(compressed);
  const module = await WebAssembly.compile(rawWasm);
  const create = glueMod.default as CreateFn;

  self.postMessage({
    type: "status",
    phase: "ready",
    downloadBytes: compressed.byteLength,
    wasmBytes: rawWasm.byteLength,
  });

  return { create, module, wasmBytes: rawWasm.byteLength };
}

function getRuntime() {
  if (!cached) {
    cached = loadRuntime().catch((err) => {
      cached = null;
      throw err;
    });
  }
  return cached;
}

self.addEventListener("message", async (event: MessageEvent<RunRequest>) => {
  const msg = event.data;
  if (!msg || msg.type !== "run") return;

  try {
    const started = performance.now();
    const { create, module } = await getRuntime();
    self.postMessage({ type: "status", phase: "running", id: msg.id });

    const result = await invoke(
      create as Parameters<typeof invoke>[0],
      { args: msg.args, files: msg.files },
      module,
      started,
    );

    self.postMessage({
      type: "result",
      id: msg.id,
      ...result,
    });
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
    });
  }
});
