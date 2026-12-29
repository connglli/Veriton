import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmod, mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { gzipSync } from "node:zlib";

const web = resolve(import.meta.dir, "..");
const root = resolve(web, "..");
const dist = join(web, "dist");

const revision = execFileSync(
  "git",
  ["-C", root, "describe", "--always", "--dirty", "--exclude=*"],
  { encoding: "utf8" },
).trim();

await mkdir(join(web, "build"), { recursive: true });
const staging = await mkdtemp(join(web, "build", "site-"));
await chmod(staging, 0o755);

const digest = (bytes: Uint8Array | string) => createHash("sha256").update(bytes).digest("hex");

async function emitAsset(name: string, ext: string, bytes: Uint8Array | string) {
  const rel = `${name}.${digest(bytes).slice(0, 16)}.${ext}`;
  await writeFile(join(staging, rel), bytes);
  return rel;
}

async function bundleScript(name: string, define: Record<string, string> = {}) {
  const result = await Bun.build({
    entrypoints: [join(web, "src", `${name}.ts`)],
    target: "browser",
    format: "esm",
    minify: true,
    define,
  });
  if (!result.success) {
    throw new AggregateError(result.logs, `Failed to bundle ${name}`);
  }
  const entry = result.outputs.find((o) => o.kind === "entry-point");
  if (!entry) throw new Error(`No entry output for ${name}`);
  return emitAsset(name, "js", new Uint8Array(await entry.arrayBuffer()));
}

async function generate() {
  await mkdir(join(staging, "assets"), { recursive: true });

  const wasmDir = join(web, "build", "veriton-wasm", "bin");
  const glue = await readFile(join(wasmDir, "veriton.mjs"));
  const wasm = await readFile(join(wasmDir, "veriton.wasm"));
  const wasmGz = gzipSync(wasm, { level: 9 });

  const hash = createHash("sha256").update(glue).update(wasm).digest("hex").slice(0, 16);
  const glueRel = `assets/veriton.${hash}.mjs`;
  const wasmRel = `assets/veriton.${hash}.wasm.gz`;

  await writeFile(join(staging, glueRel), glue);
  await writeFile(join(staging, wasmRel), wasmGz);

  const workerFile = await bundleScript("veriton.worker", {
    VERITON_ASSETS: JSON.stringify({ glue: glueRel, wasm: wasmRel }),
  });
  const appFile = await bundleScript("app", {
    WORKER_FILE: JSON.stringify(workerFile),
  });
  const styleFile = await emitAsset("style", "css", await readFile(join(web, "static/style.css")));

  const html = (await readFile(join(web, "static/index.html"), "utf8"))
    .replace("__REVISION__", revision)
    .replace('src="./app.js"', `src="./${appFile}"`)
    .replace('href="./style.css"', `href="./${styleFile}"`);

  await writeFile(join(staging, "index.html"), html);
  await writeFile(join(staging, "revision.txt"), `${revision}\n`);
  await writeFile(join(staging, ".nojekyll"), "");

  // Collect upstream third-party license texts for the bundled WASM binary.
  const emsdkDir = process.env.VERITON_WEB_EMSDK || join(web, "build", "emsdk");
  const llvmDir = process.env.VERITON_WEB_LLVM_SRC || join(web, "build", "llvm-src");
  const z3Dir = process.env.VERITON_WEB_Z3_SRC || join(web, "build", "z3-src");
  const tritonDir = join(web, "build", "triton-src");

  const licenseCandidates: Array<[string, string]> = [
    ["Veriton", join(root, "LICENSE")],
    ["Triton", join(tritonDir, "LICENSE")],
    ["LLVM / MLIR", join(llvmDir, "llvm", "LICENSE.TXT")],
    ["Z3", join(z3Dir, "LICENSE.txt")],
    ["Emscripten", join(emsdkDir, "upstream", "emscripten", "LICENSE")],
  ];

  const blocks: string[] = [];
  for (const [name, filePath] of licenseCandidates) {
    try {
      const txt = await readFile(filePath, "utf8");
      blocks.push(`=== ${name} ===\n\n${txt.trim()}\n`);
    } catch {
      // Skip if an optional override layout omits a license file.
    }
  }
  await writeFile(join(staging, "third-party-licenses.txt"), `${blocks.join("\n")}\n`);

  const rawMb = (wasm.byteLength / 1048576).toFixed(2);
  const gzMb = (wasmGz.byteLength / 1048576).toFixed(2);
  console.log(`Bundled veriton.wasm: ${rawMb} MiB raw -> ${gzMb} MiB gzipped`);
}

async function publish() {
  const backup = `${staging}.previous`;
  let hadPrev = false;
  try {
    await rename(dist, backup);
    hadPrev = true;
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
  }

  try {
    await rename(staging, dist);
  } catch (err) {
    if (hadPrev) await rename(backup, dist);
    throw err;
  }

  if (hadPrev) await rm(backup, { recursive: true, force: true });
}

try {
  await generate();
  await publish();
} finally {
  await rm(staging, { recursive: true, force: true });
}

console.log(
  `\n=============================================\nStatic site: ${dist}\nServe: python3 -m http.server 8000 --directory web/dist\nOpen:  http://localhost:8000/\n`,
);
