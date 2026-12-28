// Shared WebAssembly command runner for browser workers and Node probes.

/**
 * @typedef {{
 *   callMain(args: string[]): number,
 *   HEAPU8: Uint8Array,
 *   FS: {
 *     mkdirTree(path: string): void,
 *     writeFile(path: string, text: string): void,
 *   },
 * }} WasmInstance
 */

/**
 * @param {(options: Record<string, unknown>) => Promise<WasmInstance>} create
 * @param {{ args: string[], stdin?: string, files?: Record<string, string> }} request
 * @param {Uint8Array | WebAssembly.Module} binary
 * @param {number} [started]
 */
export async function invoke(create, request, binary, started = performance.now()) {
  /** @type {string[]} */
  const stdout = [];
  /** @type {string[]} */
  const stderr = [];
  const input = new TextEncoder().encode(request.stdin ?? "");
  let offset = 0;

  /** @type {Record<string, unknown>} */
  const options = {
    noInitialRun: true,
    stdin: () => (offset < input.length ? input[offset++] : null),
    print: (line) => stdout.push(String(line)),
    printErr: (line) => stderr.push(String(line)),
    // Prevent Emscripten's default Node quit handler from mutating process.exitCode.
    quit: (_status, toThrow) => {
      throw toThrow;
    },
  };

  if (binary instanceof WebAssembly.Module) {
    options.instantiateWasm = (imports, receive) => {
      WebAssembly.instantiate(binary, imports).then((instance) => {
        receive(instance, binary);
      });
      return {};
    };
  } else {
    options.wasmBinary = binary;
  }

  const tool = await create(options);
  for (const [path, text] of Object.entries(request.files ?? {})) {
    const slash = path.lastIndexOf("/");
    if (slash > 0) tool.FS.mkdirTree(path.slice(0, slash));
    tool.FS.writeFile(path, text);
  }

  const ready = performance.now();
  let exit = 2;
  try {
    exit = tool.callMain(request.args);
  } catch (err) {
    if (err && typeof err === "object" && "status" in err && typeof err.status === "number") {
      exit = err.status;
    } else {
      stderr.push(String(err));
      exit = 2;
    }
  }
  const ended = performance.now();

  return {
    exit,
    stdout: stdout.join("\n"),
    stderr: stderr.join("\n"),
    ms: ended - started,
    loadMs: ready - started,
    runMs: ended - ready,
    linearMemoryBytes: tool.HEAPU8.buffer.byteLength,
  };
}
