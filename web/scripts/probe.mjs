#!/usr/bin/env node
// Smoke-test and verify veriton.wasm across veriton-tv, veriton-exec, and veriton-eval.

import { readFile, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { invoke } from "../src/wasm.mjs";

const scriptsDir = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(scriptsDir, "..");
const binDir = join(webRoot, "build", "veriton-wasm", "bin");
const gluePath = join(binDir, "veriton.mjs");
const wasmPath = join(binDir, "veriton.wasm");

const { default: createVeriton } = await import(pathToFileURL(gluePath).href);
const wasmBytes = await readFile(wasmPath);
const module = await WebAssembly.compile(wasmBytes);

const ADD_COMM_OK = `module {
  tt.func @src(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %x, %y : i32
    tt.return %r : i32
  }
  tt.func @tgt(%x: i32, %y: i32) -> i32 {
    %r = arith.addi %y, %x : i32
    tt.return %r : i32
  }
}
`;

const SHR_BUG = `module {
  tt.func @src(%x: i32, %s: i32) -> i32 {
    %r = arith.shrsi %x, %s : i32
    tt.return %r : i32
  }
  tt.func @tgt(%x: i32, %s: i32) -> i32 {
    %r = arith.shrui %x, %s : i32
    tt.return %r : i32
  }
}
`;

const PASS_INPUT = `module {
  tt.func @f(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %r = arith.addi %x, %c0 : i32
    tt.return %r : i32
  }
}
`;

const AXIS_OK = `module {
  tt.func @k(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}) -> tensor<4x!tt.ptr<f32>> {
    %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
    %splat = tt.splat %p : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ptrs = tt.addptr %splat, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.return %ptrs : tensor<4x!tt.ptr<f32>>
  }
}
`;

const TRITON_COMBINE = `module {
  tt.func @addptr_combine(%p: !tt.ptr<f32>, %a: i32, %b: i32) -> !tt.ptr<f32> {
    %p1 = tt.addptr %p, %a : !tt.ptr<f32>, i32
    %p2 = tt.addptr %p1, %b : !tt.ptr<f32>, i32
    tt.return %p2 : !tt.ptr<f32>
  }
}
`;

const FP8_ROUNDTRIP = `module {
  tt.func @src(%x: f8E4M3FN) -> f8E4M3FN {
    %w = arith.extf %x : f8E4M3FN to f16
    %n = arith.truncf %w : f16 to f8E4M3FN
    tt.return %n : f8E4M3FN
  }
  tt.func @tgt(%x: f8E4M3FN) -> f8E4M3FN {
    tt.return %x : f8E4M3FN
  }
}
`;

const HARD_TIMEOUT = `module {
  tt.func @src(%a: i64, %b: i64, %c: i64) -> i64 {
    %m1 = arith.muli %a, %b : i64
    %r1 = arith.remui %m1, %c : i64
    %m2 = arith.muli %r1, %b : i64
    %r2 = arith.remui %m2, %c : i64
    tt.return %r2 : i64
  }
  tt.func @tgt(%a: i64, %b: i64, %c: i64) -> i64 {
    %b2 = arith.muli %b, %b : i64
    %m = arith.muli %a, %b2 : i64
    %r = arith.remui %m, %c : i64
    tt.return %r : i64
  }
}
`;

const cases = [
  {
    name: "tv-version",
    args: ["veriton-tv", "--version"],
    files: {},
    expectExit: 0,
    expectOut: "Veriton (Z3 ",
  },
  {
    name: "tv-help",
    args: ["veriton-tv", "-h"],
    files: {},
    expectExit: 0,
    expectOut: "--version",
  },
  {
    name: "exec-help",
    args: ["veriton-exec", "-h"],
    files: {},
    expectExit: 0,
    expectOut: "--version",
  },
  {
    name: "eval-help",
    args: ["veriton-eval", "-h"],
    files: {},
    expectExit: 0,
    expectOut: "--version",
  },
  {
    name: "tv-verified",
    args: ["veriton-tv", "/work/input.mlir"],
    files: { "/work/input.mlir": ADD_COMM_OK },
    expectExit: 0,
    expectOut: "Transformation seems to be correct!",
  },
  {
    name: "tv-refuted",
    args: ["veriton-tv", "/work/input.mlir"],
    files: { "/work/input.mlir": SHR_BUG },
    expectExit: 1,
    expectOut: "Transformation doesn't verify!",
  },
  {
    name: "tv-default-opt",
    args: ["veriton-tv", "/work/input.mlir"],
    files: { "/work/input.mlir": TRITON_COMBINE },
    expectExit: 0,
    expectOut: "Transformation seems to be correct!",
  },
  {
    name: "tv-passes",
    args: ["veriton-tv", "--passes=canonicalize", "/work/input.mlir"],
    files: { "/work/input.mlir": PASS_INPUT },
    expectExit: 0,
    expectOut: "Transformation seems to be correct!",
  },
  {
    name: "tv-triton-combine",
    args: ["veriton-tv", "--passes=triton-combine", "/work/input.mlir"],
    files: { "/work/input.mlir": TRITON_COMBINE },
    expectExit: 0,
    expectOut: "Transformation seems to be correct!",
  },
  {
    name: "tv-fp8-e4m3fn",
    args: ["veriton-tv", "/work/input.mlir"],
    files: { "/work/input.mlir": FP8_ROUNDTRIP },
    expectExit: 0,
    expectOut: "Transformation seems to be correct!",
  },
  {
    name: "tv-axis-info",
    args: ["veriton-tv", "--check-axis-info", "/work/input.mlir"],
    files: { "/work/input.mlir": AXIS_OK },
    expectExit: 0,
    expectOut: "All checked AxisInfo facts are sound!",
  },
  {
    name: "tv-polling-timeout",
    args: ["veriton-tv", "--smt-to=50", "/work/input.mlir"],
    files: { "/work/input.mlir": HARD_TIMEOUT },
    expectExit: 2,
    expectOut: "UNKNOWN:",
  },
  {
    name: "tv-json",
    args: ["veriton-tv", "--json", "/work/input.mlir"],
    files: { "/work/input.mlir": ADD_COMM_OK },
    expectExit: 0,
    expectOut: '"status": "correct"',
  },
  {
    name: "exec-witness",
    args: ["veriton-exec", "--arg=0=7", "/work/input.mlir"],
    files: { "/work/input.mlir": PASS_INPUT },
    expectExit: 0,
    expectOut: "Status: UB-free",
  },
  {
    name: "eval-single",
    args: ["veriton-eval", "--eval", "--arg=0=42", "/work/input.mlir"],
    files: { "/work/input.mlir": PASS_INPUT },
    expectExit: 0,
    expectOut: "0x2a",
  },
  {
    name: "eval-refute",
    args: ["veriton-eval", "--arg=0=-1", "--arg=1=1", "/work/input.mlir"],
    files: { "/work/input.mlir": SHR_BUG },
    expectExit: 1,
    expectOut: "CONFIRMED_VAL:",
  },
  {
    name: "tv-alloc-smem-pass",
    args: ["veriton-tv", "--passes=allocate-shared-memory", "/work/input.mlir"],
    files: { "/work/input.mlir": PASS_INPUT },
    expectExit: 0,
    expectOut: "Transformation seems to be correct!",
  },
  {
    name: "tv-unknown-flag",
    args: ["veriton-tv", "--definitely-unknown-flag", "/work/input.mlir"],
    files: { "/work/input.mlir": PASS_INPUT },
    expectExit: 1,
    expectOut: "",
    expectErr: "Unknown command line argument",
  },
];

const report = [];
let failed = 0;

for (const c of cases) {
  const res = await invoke(createVeriton, { args: c.args, files: c.files }, module);
  const ok =
    res.exit === c.expectExit &&
    res.stdout.includes(c.expectOut) &&
    (!c.expectErr || res.stderr.includes(c.expectErr));
  report.push({
    name: c.name,
    ok,
    exit: res.exit,
    ms: Math.round(res.ms * 10) / 10,
    loadMs: Math.round(res.loadMs * 10) / 10,
    runMs: Math.round(res.runMs * 10) / 10,
    linearMemoryBytes: res.linearMemoryBytes,
  });
  if (!ok) {
    failed++;
    console.error(`FAIL ${c.name}: exit=${res.exit} (expected ${c.expectExit})`);
    console.error("stdout:", res.stdout);
    console.error("stderr:", res.stderr);
  } else {
    console.log(`PASS ${c.name} (${res.ms.toFixed(1)} ms)`);
  }
}

// Verify single-use re-entry guard returns exit 2 cleanly on a second callMain().
{
  const errs = [];
  const prevExitCode = process.exitCode;
  try {
    const inst = await createVeriton({
      noInitialRun: true,
      print: () => {},
      printErr: (s) => errs.push(String(s)),
      wasmBinary: wasmBytes,
    });
    const first = inst.callMain(["veriton-tv", "--version"]);
    const second = inst.callMain(["veriton-tv", "--version"]);
    const ok = first === 0 && second === 2 && errs.some((e) => e.includes("single-use"));
    if (!ok) {
      failed++;
      console.error(
        `FAIL single-use-guard: first=${first}, second=${second}, errs=${errs.join("; ")}`,
      );
    } else {
      console.log("PASS single-use-guard");
    }
  } finally {
    process.exitCode = prevExitCode;
  }
}

await writeFile(
  join(webRoot, "build", "probe.json"),
  JSON.stringify({ wasmBytes: wasmBytes.byteLength, results: report }, null, 2) + "\n",
);

if (failed > 0) {
  process.exit(1);
}
if (process.exitCode && process.exitCode !== 0) {
  console.error(`FAIL: invoke() leaked non-zero process.exitCode=${process.exitCode}`);
  process.exit(1);
}
console.log(
  `All ${cases.length} WebAssembly probes passed (veriton.wasm = ${(wasmBytes.byteLength / 1048576).toFixed(2)} MiB).`,
);
