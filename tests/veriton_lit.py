"""Custom LLVM lit test format for Veriton (modeled after Alive2's Alive2Test).

Supports both styles seamlessly:
1. Standard `// RUN:` shell tests (executed via lit.formats.ShTest with `%veriton-tv`,
   `%veriton-exec`, `%veriton-eval`, `%FileCheck`, `%s`, `%t`).
2. Declarative Alive2-style tests where banner directives are parsed strictly by
   this test harness (never by the Veriton binaries):
     - `*.srctgt.mlir` : `veriton-tv [args] <file>` (@src => @tgt)
     - `*.src.mlir`    : `veriton-tv [args] <file> <file.tgt.mlir>` (paired modules;
                         `*.tgt.mlir` files are not run standalone)
     - `*.ident.mlir`  : `veriton-tv [args] <file> <file>` (reflexive identity check)
     - `*.exec.mlir`   : `veriton-exec [args] <file>` (symbolic execution check)
     - `*.mlir`        : `veriton-tv` with `// PASSES:` or `// CHECK-AXIS-INFO`

   Supported directives:
     // TEST-ARGS: --unroll=4 --allow-poison-input
     // PASSES: canonicalize
     // CHECK-AXIS-INFO
     // ERROR: <expected error substring>
     // CHECK: <expected output substring>
     // CHECK-NOT: <forbidden output substring>
     // EXPECT-EVAL: <expected veriton-eval output substring>
"""
import os
import re
import shlex
import subprocess
import lit.Test
import lit.formats


def _parse_directives(path):
    test_args = []
    passes = None
    check_axis = False
    expected_error = None
    expected_eval = None
    checks = []
    check_nots = []
    has_run = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("// RUN:") or s.startswith("# RUN:"):
                has_run = True
            elif s.startswith("// TEST-ARGS:"):
                test_args.extend(shlex.split(s[len("// TEST-ARGS:"):].strip()))
            elif s.startswith("// PASSES:"):
                passes = s[len("// PASSES:"):].strip()
            elif s == "// CHECK-AXIS-INFO":
                check_axis = True
            elif s.startswith("// ERROR:"):
                expected_error = s[len("// ERROR:"):].strip()
            elif s.startswith("// EXPECT-EVAL:"):
                expected_eval = s[len("// EXPECT-EVAL:"):].strip()
            elif s.startswith("// CHECK:"):
                checks.append(s[len("// CHECK:"):].strip())
            elif s.startswith("// CHECK-NOT:"):
                check_nots.append(s[len("// CHECK-NOT:"):].strip())
    return {
        "has_run": has_run,
        "test_args": test_args,
        "passes": passes,
        "check_axis": check_axis,
        "expected_error": expected_error,
        "expected_eval": expected_eval,
        "checks": checks,
        "check_nots": check_nots,
    }


def _extract_cex_args(output):
    args = []
    for line in output.splitlines():
        m = re.match(r"^\s+%arg(\d+)\s*=\s*(.+)$", line)
        if m:
            args.append(f"--arg={m.group(1)}={m.group(2).strip()}")
    return args


class VeritonTestFormat(lit.formats.ShTest):
    def __init__(self, veriton_tv, veriton_exec, veriton_eval):
        super().__init__(execute_external=False)
        self.veriton_tv = veriton_tv
        self.veriton_exec = veriton_exec
        self.veriton_eval = veriton_eval

    def getTestsInDirectory(self, testSuite, path_in_suite, litConfig, localConfig):
        for test in super().getTestsInDirectory(
            testSuite, path_in_suite, litConfig, localConfig
        ):
            if test.getSourcePath().endswith(".tgt.mlir"):
                continue
            yield test

    def execute(self, test, litConfig):
        path = test.getSourcePath()
        dirs = _parse_directives(path)
        if dirs["has_run"] or path.endswith(".test"):
            return super().execute(test, litConfig)

        # Declarative veriton-exec test (*.exec.mlir)
        if path.endswith(".exec.mlir"):
            cmd = [self.veriton_exec] + dirs["test_args"] + [path]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            except subprocess.TimeoutExpired:
                return lit.Test.FAIL, f"Timed out running: {' '.join(cmd)}"
            out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
            if "VERITON_ERROR:" in out or "UNKNOWN:" in out:
                return (
                    lit.Test.FAIL,
                    f"Command: {' '.join(cmd)}\nUnexpected error/unknown (exit={proc.returncode}):\n{out}",
                )
            for chk in dirs["checks"]:
                if chk not in out:
                    return (
                        lit.Test.FAIL,
                        f"Command: {' '.join(cmd)}\nMissing CHECK substring: {chk!r}\nOutput:\n{out}",
                    )
            for cnot in dirs["check_nots"]:
                if cnot in out:
                    return (
                        lit.Test.FAIL,
                        f"Command: {' '.join(cmd)}\nFound forbidden CHECK-NOT substring: {cnot!r}\nOutput:\n{out}",
                    )
            if not dirs["checks"] and not dirs["check_nots"] and proc.returncode != 0:
                return (
                    lit.Test.FAIL,
                    f"Command: {' '.join(cmd)}\nExpected exit=0, got {proc.returncode}\nOutput:\n{out}",
                )
            return lit.Test.PASS, ""

        # Declarative veriton-tv test (*.srctgt.mlir, *.src.mlir, *.ident.mlir, *.mlir)
        cmd = [self.veriton_tv] + dirs["test_args"]
        if dirs["check_axis"]:
            cmd.append("--check-axis-info")
        elif dirs["passes"]:
            cmd.append(f"--passes={dirs['passes']}")

        if path.endswith(".src.mlir"):
            tgt_path = path[: -len(".src.mlir")] + ".tgt.mlir"
            if not os.path.isfile(tgt_path):
                return lit.Test.FAIL, f"Missing paired target file: {tgt_path}"
            cmd.extend([path, tgt_path])
        elif path.endswith(".ident.mlir"):
            cmd.extend([path, path])
        else:
            cmd.append(path)

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return lit.Test.FAIL, f"Timed out running: {' '.join(cmd)}"

        out = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")

        for chk in dirs["checks"]:
            if chk not in out:
                return (
                    lit.Test.FAIL,
                    f"Command: {' '.join(cmd)}\nMissing CHECK substring: {chk!r}\nOutput:\n{out}",
                )
        for cnot in dirs["check_nots"]:
            if cnot in out:
                return (
                    lit.Test.FAIL,
                    f"Command: {' '.join(cmd)}\nFound forbidden CHECK-NOT substring: {cnot!r}\nOutput:\n{out}",
                )

        if dirs["expected_error"] is not None:
            ok_banner = "Transformation doesn't verify!" in out
            ok_sub = dirs["expected_error"] in out
            if proc.returncode != 1 or not ok_banner or not ok_sub:
                return (
                    lit.Test.FAIL,
                    f"Command: {' '.join(cmd)}\n"
                    f"Expected exit=1 and ERROR substring: {dirs['expected_error']!r}\n"
                    f"Actual exit={proc.returncode}\nOutput:\n{out}",
                )
        elif not dirs["checks"] and not dirs["check_nots"]:
            expect_ok = (
                "All checked AxisInfo facts are sound!"
                if dirs["check_axis"]
                else "Transformation seems to be correct!"
            )
            ok_summary = True
            if not dirs["check_axis"]:
                ok_summary = (
                    "0 incorrect transformations" in out
                    and "0 failed-to-prove transformations" in out
                    and "0 Veriton errors" in out
                )
            if proc.returncode != 0 or expect_ok not in out or not ok_summary:
                return (
                    lit.Test.FAIL,
                    f"Command: {' '.join(cmd)}\n"
                    f"Expected exit=0, {expect_ok!r}, and zero incorrect/unknown/error\n"
                    f"Actual exit={proc.returncode}\nOutput:\n{out}",
                )

        # Optional concrete counterexample cross-check via veriton-eval
        if dirs["expected_eval"] is not None:
            eval_cmd = [self.veriton_eval]
            for a in dirs["test_args"]:
                if a.startswith("--unroll="):
                    eval_cmd.append(f"--unroll={int(a.split('=', 1)[1]) + 4}")
            if dirs["check_axis"]:
                eval_cmd.append("--check-axis-info")
            elif dirs["passes"]:
                eval_cmd.append(f"--passes={dirs['passes']}")
            eval_cmd.extend(_extract_cex_args(out))
            if path.endswith(".src.mlir"):
                eval_cmd.extend([path, path[: -len(".src.mlir")] + ".tgt.mlir"])
            elif path.endswith(".ident.mlir"):
                eval_cmd.extend([path, path])
            else:
                eval_cmd.append(path)
            ep = subprocess.run(eval_cmd, capture_output=True, text=True, timeout=15)
            eout = ep.stdout + ("\n" + ep.stderr if ep.stderr else "")
            if dirs["expected_eval"] not in eout:
                return (
                    lit.Test.FAIL,
                    f"veriton-eval cross-check failed!\n"
                    f"Command: {' '.join(eval_cmd)}\n"
                    f"Expected substring: {dirs['expected_eval']!r}\n"
                    f"Actual exit={ep.returncode}\nOutput:\n{eout}",
                )

        return lit.Test.PASS, ""
