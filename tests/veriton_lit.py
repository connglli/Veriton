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
     - `*.exec.mlir`   : `veriton-exec [args] <file>` (symbolic execution check +
                         automatic witness/UB/poison cross-check against `veriton-eval --eval`,
                         unless `// SKIP-EVAL-CROSSCHECK` is present)
     - `*.mlir`        : `veriton-tv` with `// PASSES:` or `// CHECK-AXIS-INFO`

   Supported directives:
     // TEST-ARGS: --unroll=4 --allow-poison-input
     // PASSES: canonicalize
     // CHECK-AXIS-INFO
     // ERROR: <expected error substring>
     // CHECK: <expected output substring>
     // CHECK-NOT: <forbidden output substring>
     // EXPECT-EVAL: <expected veriton-eval output substring>
     // SKIP-EVAL-CROSSCHECK
"""

import os
import re
import shlex
import subprocess

import lit.formats
import lit.Test
import lit.TestRunner

_KNOWN_DIRECTIVES = {
  "RUN",
  "TEST-ARGS",
  "PASSES",
  "CHECK-AXIS-INFO",
  "ERROR",
  "EXPECT-EVAL",
  "CHECK",
  "CHECK-NOT",
  "SKIP-EVAL-CROSSCHECK",
}

_IGNORED_COMMENT_PREFIXES = {
  "NOTE",
  "TODO",
  "FIXME",
  "REQUIRES",
  "UNSUPPORTED",
  "XFAIL",
  "COM",
  "DEFINE",
  "REDEFINE",
}


_BOOL_DIRECTIVES = {"CHECK-AXIS-INFO", "SKIP-EVAL-CROSSCHECK"}
_SINGLE_DIRECTIVES = {"PASSES", "ERROR", "EXPECT-EVAL", "CHECK-AXIS-INFO", "SKIP-EVAL-CROSSCHECK"}


def _has_bool_flag(args, flag_name):
  """Check if an llvm::cl boolean flag (e.g. 'check-ub') is enabled in `args`."""
  enabled = False
  for tok in args:
    if tok in (f"--{flag_name}", f"-{flag_name}"):
      enabled = True
    elif tok.startswith((f"--{flag_name}=", f"-{flag_name}=")):
      val = tok.split("=", 1)[1].lower()
      if val in ("true", "1", ""):
        enabled = True
      elif val in ("false", "0"):
        enabled = False
  return enabled


def _expected_eval_returncode(expected_sub):
  if expected_sub.startswith("CONFIRMED_"):
    return 1
  if expected_sub.startswith(("AXISINFO_CONCRETE_OK", "DISAGREE_EQUAL")):
    return 0
  if expected_sub.startswith("DISAGREE_SRC_UB"):
    return 3
  if expected_sub.startswith(("EVAL_UNSUPPORTED", "EVAL_BOUND_HIT", "EVAL_APPROX", "EVAL_ERROR")):
    return 2
  return None


def _parse_directives(path):
  test_args = []
  passes = None
  check_axis = False
  expected_error = None
  expected_eval = None
  checks = []
  check_nots = []
  unknown_directives = []
  bad_directives = []
  seen_single = {}
  skip_eval_crosscheck = False
  has_run = False
  with open(path, encoding="utf-8", errors="ignore") as f:
    for lineno, line in enumerate(f, 1):
      s = line.strip()
      if s.startswith(("// RUN:", "# RUN:")):
        has_run = True
        continue
      m = re.match(r"^//(\s*)([A-Z][A-Z0-9_-]+)(\s*)(:?)(.*)$", s)
      if not m:
        continue
      sp1, key, sp2, colon, rest = m.groups()
      if key in _KNOWN_DIRECTIVES:
        if key in _BOOL_DIRECTIVES:
          if sp1 != " " or sp2 != "" or colon != "" or rest.strip() != "":
            bad_directives.append(f"line {lineno}: malformed boolean directive {s!r}")
            continue
        elif sp1 != " " or sp2 != "" or colon != ":":
          bad_directives.append(f"line {lineno}: malformed directive {s!r}")
          continue
        if key in _SINGLE_DIRECTIVES:
          if key in seen_single:
            bad_directives.append(f"line {lineno}: duplicate directive {key}")
            continue
          seen_single[key] = lineno
        if key == "TEST-ARGS":
          test_args.extend(shlex.split(rest.strip()))
        elif key == "PASSES":
          passes = rest.strip()
        elif key == "CHECK-AXIS-INFO":
          check_axis = True
        elif key == "ERROR":
          expected_error = rest.strip()
        elif key == "EXPECT-EVAL":
          expected_eval = rest.strip()
        elif key == "CHECK":
          checks.append(rest.strip())
        elif key == "CHECK-NOT":
          check_nots.append(rest.strip())
        elif key == "SKIP-EVAL-CROSSCHECK":
          skip_eval_crosscheck = True
      elif key not in _IGNORED_COMMENT_PREFIXES and (colon == ":" or rest.strip() == ""):
        unknown_directives.append(key)
  if has_run:
    unknown_directives = []
    bad_directives = []
  return {
    "has_run": has_run,
    "test_args": test_args,
    "passes": passes,
    "check_axis": check_axis,
    "expected_error": expected_error,
    "expected_eval": expected_eval,
    "checks": checks,
    "check_nots": check_nots,
    "unknown_directives": unknown_directives,
    "bad_directives": bad_directives,
    "skip_eval_crosscheck": skip_eval_crosscheck,
  }


def _grid_flags_from_map(pid_map, nprog_map):
  flags = []
  if pid_map:
    flags.append(f"--program-id={pid_map.get('x', 0)},{pid_map.get('y', 0)},{pid_map.get('z', 0)}")
  if nprog_map:
    flags.append(
      f"--num-programs={nprog_map.get('x', 1)},{nprog_map.get('y', 1)},{nprog_map.get('z', 1)}"
    )
  return flags


def _parse_grid_int(tok):
  tok = tok.strip()
  if tok.startswith("#x"):
    return int(tok[2:], 16)
  if tok.startswith("#b"):
    return int(tok[2:], 2)
  return int(tok, 0)


def _extract_cex_args(output):
  args = []
  pid_map = {}
  nprog_map = {}
  for line in output.splitlines():
    m = re.match(r"^\s+%arg(\d+)\s*=\s*(.+)$", line)
    if m:
      args.append(f"--arg={m.group(1)}={m.group(2).strip()}")
      continue
    mp = re.match(r"^\s+program_id\.([xyz])\s*=\s*(.+)$", line)
    if mp:
      pid_map[mp.group(1)] = _parse_grid_int(mp.group(2))
      continue
    mn = re.match(r"^\s+num_programs\.([xyz])\s*=\s*(.+)$", line)
    if mn:
      nprog_map[mn.group(1)] = _parse_grid_int(mn.group(2))
  args.extend(_grid_flags_from_map(pid_map, nprog_map))
  return args


def _split_top_level_commas(s):
  parts, cur, depth = [], [], 0
  for ch in s:
    if ch in "([{":
      depth += 1
    elif ch in ")]}":
      depth -= 1
    if ch == "," and depth == 0:
      parts.append("".join(cur).strip())
      cur = []
    else:
      cur.append(ch)
  if cur:
    parts.append("".join(cur).strip())
  return parts


def _parse_bit_tok(tok):
  if tok.startswith("#x"):
    return int(tok[2:], 16), (len(tok) - 2) * 4
  if tok.startswith("#b"):
    return int(tok[2:], 2), len(tok) - 2
  raise ValueError(f"Unrecognized bit token: {tok!r}")


def _canonical_atom(s):
  s = s.strip()
  if s == "poison":
    return ("poison",)
  if s.startswith("#x"):
    return ("bits", int(s[2:], 16))
  if s.startswith("#b"):
    return ("bits", int(s[2:], 2))
  if s.startswith("0x"):
    return ("bits", int(s[2:], 16))
  m = re.match(r"^\(_\s+(\+zero|-zero|\+oo|-oo|NaN)\s+(\d+)\s+(\d+)\)$", s)
  if m:
    kind, eb, sb = m.group(1), int(m.group(2)), int(m.group(3))
    if kind == "NaN":
      return ("nan", None)
    if kind == "+zero":
      return ("bits", 0)
    if kind == "-zero":
      return ("bits", 1 << (eb + sb - 1))
    exp_ones = ((1 << eb) - 1) << (sb - 1)
    if kind == "+oo":
      return ("bits", exp_ones)
    return ("bits", (1 << (eb + sb - 1)) | exp_ones)
  m = re.match(r"^\(fp\s+(\S+)\s+(\S+)\s+(\S+)\)$", s)
  if m:
    sv, _ = _parse_bit_tok(m.group(1))
    ev, eb = _parse_bit_tok(m.group(2))
    mv, mb = _parse_bit_tok(m.group(3))
    return ("bits", (sv << (eb + mb)) | (ev << mb) | mv)
  # veriton-eval float format: `<str> (0x<hex>)`
  m = re.match(r"^(\S+)\s+\(0x([0-9a-fA-F]+)\)$", s)
  if m:
    txt, hx = m.group(1), m.group(2)
    if "NaN" in txt or "nan" in txt:
      return ("nan", int(hx, 16))
    return ("bits", int(hx, 16))
  return ("raw", s)


def _canonical_equal(a, b):
  if a[0] == "vec" and b[0] == "vec":
    return len(a[1]) == len(b[1]) and all(
      _canonical_equal(x, y) for x, y in zip(a[1], b[1], strict=True)
    )
  if a[0] == "struct" and b[0] == "struct":
    return len(a[1]) == len(b[1]) and all(
      ka == kb and _canonical_equal(va, vb) for (ka, va), (kb, vb) in zip(a[1], b[1], strict=True)
    )
  if a[0] == "nan" and b[0] == "nan":
    return True
  # f8E4M3FN is printed as bv(8) (#x7f / #xff) in veriton-exec and `NaN (0x7f)` in veriton-eval.
  if a[0] == "bits" and b[0] == "nan" and b[1] in (0x7F, 0xFF):
    return a[1] in (0x7F, 0xFF)
  if b[0] == "bits" and a[0] == "nan" and a[1] in (0x7F, 0xFF):
    return b[1] in (0x7F, 0xFF)
  return a == b


def _canonical_value(s):
  s = s.strip()
  if s.startswith("[") and s.endswith("]"):
    elems = [_canonical_atom(p) for p in _split_top_level_commas(s[1:-1]) if p and p != "..."]
    return ("vec", tuple(elems))
  if s.startswith("{") and s.endswith("}"):
    fields = []
    for part in _split_top_level_commas(s[1:-1]):
      if "=" not in part:
        return ("raw", s)
      k, v = part.split("=", 1)
      fields.append((k.strip(), _canonical_value(v.strip())))
    return ("struct", tuple(fields))
  return _canonical_atom(s)


def _parse_exec_models(output):
  """Parse per-function sections from veriton-exec stdout."""
  funcs = []
  cur = None
  sec = None
  for line in output.splitlines():
    m = re.match(r"^Function:\s+@(\S+)\s+\(", line)
    if m:
      cur = {
        "func": m.group(1),
        "status": "",
        "defined": None,
        "ub": None,
        "poison": None,
      }
      funcs.append(cur)
      sec = None
      continue
    if cur is None:
      continue
    if line.startswith("Status:"):
      cur["status"] = line[len("Status:") :].strip()
      sec = None
    elif line.startswith("Sample defined execution:"):
      cur["defined"] = {"args": [], "rets": {}, "pid": {}, "nprog": {}}
      sec = cur["defined"]
    elif line.startswith("UB counterexample:"):
      cur["ub"] = {"args": [], "rets": {}, "pid": {}, "nprog": {}}
      sec = cur["ub"]
    elif line.startswith("Poison return counterexample:"):
      cur["poison"] = {"args": [], "rets": {}, "pid": {}, "nprog": {}}
      sec = cur["poison"]
    elif line.startswith("Return poison:"):
      sec = None
    elif sec is not None:
      ma = re.match(r"^\s+%arg(\d+)\s*=\s*(.+)$", line)
      if ma:
        sec["args"].append(f"--arg={ma.group(1)}={ma.group(2).strip()}")
        continue
      mp = re.match(r"^\s+program_id\.([xyz])\s*=\s*(.+)$", line)
      if mp:
        sec["pid"][mp.group(1)] = _parse_grid_int(mp.group(2))
        continue
      mn = re.match(r"^\s+num_programs\.([xyz])\s*=\s*(.+)$", line)
      if mn:
        sec["nprog"][mn.group(1)] = _parse_grid_int(mn.group(2))
        continue
      mr = re.match(r"^\s+ret_(\d+)\s*=\s*(.+)$", line)
      if mr:
        sec["rets"][int(mr.group(1))] = mr.group(2).strip()
        continue
      if line.strip() == "" or line.startswith("---"):
        sec = None
  for fn in funcs:
    for key in ("defined", "ub", "poison"):
      if fn[key] is not None:
        fn[key]["args"].extend(_grid_flags_from_map(fn[key]["pid"], fn[key]["nprog"]))
  return funcs


def _parse_eval_single_output(output):
  outcome = None
  rets = {}
  ret_poison = None
  for line in output.splitlines():
    if line.startswith("Outcome:"):
      outcome = line[len("Outcome:") :].strip()
    elif line.startswith("Return poison:"):
      ret_poison = line[len("Return poison:") :].strip()
    else:
      mr = re.match(r"^\s+ret_(\d+)\s*=\s*(.+)$", line)
      if mr:
        rets[int(mr.group(1))] = mr.group(2).strip()
  return outcome, rets, ret_poison


class VeritonTestFormat(lit.formats.ShTest):
  def __init__(self, veriton_tv, veriton_exec, veriton_eval):
    super().__init__(execute_external=False)
    self.veriton_tv = veriton_tv
    self.veriton_exec = veriton_exec
    self.veriton_eval = veriton_eval

  def getTestsInDirectory(self, testSuite, path_in_suite, litConfig, localConfig):
    for test in super().getTestsInDirectory(testSuite, path_in_suite, litConfig, localConfig):
      if test.getSourcePath().endswith(".tgt.mlir"):
        continue
      yield test

  def _crosscheck_exec_with_eval(self, path, dirs, exec_out):
    base_args = ["--eval"]
    for i, a in enumerate(dirs["test_args"]):
      if a.startswith("--unroll="):
        base_args.append(f"--unroll={int(a.split('=', 1)[1]) + 4}")
      elif a == "--unroll" and i + 1 < len(dirs["test_args"]):
        base_args.append(f"--unroll={int(dirs['test_args'][i + 1]) + 4}")
      elif a == "--cex-full":
        base_args.append("--cex-full")

    def run_eval(cmd):
      try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15), None
      except subprocess.TimeoutExpired:
        return None, f"veriton-eval timed out during cross-check: {' '.join(cmd)}"

    models = _parse_exec_models(exec_out)
    if not models:
      return (
        f"veriton-exec <-> veriton-eval cross-check found no parsed functions in output:\n"
        f"{exec_out}"
      )

    for fn_info in models:
      fn = fn_info["func"]
      # Check 1: Sample defined execution -> Outcome: OK + exact return values
      # (Also cross-check 0-arg void UB-free functions that omit the witness block.)
      if fn_info["defined"] is not None or fn_info["status"].startswith("UB-free"):
        m = fn_info["defined"] or {"args": [], "rets": {}}
        cmd = [self.veriton_eval] + base_args + [f"--func={fn}"] + m["args"] + [path]
        ep, terr = run_eval(cmd)
        if terr is not None:
          return terr
        eout = ep.stdout + ("\n" + ep.stderr if ep.stderr else "")
        outcome, erets, _ = _parse_eval_single_output(eout)
        if ep.returncode != 0 or outcome != "OK":
          return (
            f"veriton-exec <-> veriton-eval cross-check failed on @{fn} "
            f"(Sample defined execution)!\nCommand: {' '.join(cmd)}\n"
            f"Expected exit=0 and Outcome: OK, got exit={ep.returncode}\nOutput:\n{eout}"
          )
        for ridx, z3_val in m["rets"].items():
          if ridx not in erets:
            return (
              f"veriton-exec <-> veriton-eval missing ret_{ridx} on @{fn}\n"
              f"Command: {' '.join(cmd)}\nOutput:\n{eout}"
            )
          c_exec = _canonical_value(z3_val)
          c_eval = _canonical_value(erets[ridx])
          if not _canonical_equal(c_exec, c_eval):
            return (
              f"veriton-exec <-> veriton-eval return mismatch on @{fn} ret_{ridx}!\n"
              f"Command: {' '.join(cmd)}\n"
              f"veriton-exec: {z3_val!r} -> {c_exec}\n"
              f"veriton-eval: {erets[ridx]!r} -> {c_eval}\nOutput:\n{eout}"
            )

      # Check 2: UB counterexample (or 0-arg Always UB with no witness block) -> Outcome: UB
      if fn_info["ub"] is not None or fn_info["status"] == "Always UB":
        m = fn_info["ub"] or {"args": []}
        cmd = [self.veriton_eval] + base_args + [f"--func={fn}"] + m["args"] + [path]
        ep, terr = run_eval(cmd)
        if terr is not None:
          return terr
        eout = ep.stdout + ("\n" + ep.stderr if ep.stderr else "")
        outcome, _, _ = _parse_eval_single_output(eout)
        if ep.returncode != 1 or not (outcome and outcome.startswith("UB")):
          return (
            f"veriton-exec <-> veriton-eval cross-check failed on @{fn} "
            f"(UB counterexample)!\nCommand: {' '.join(cmd)}\n"
            f"Expected exit=1 and Outcome: UB, got exit={ep.returncode}\nOutput:\n{eout}"
          )

      # Check 3: Poison return counterexample -> Outcome: OK + Return poison: yes + matching rets
      if fn_info["poison"] is not None:
        m = fn_info["poison"]
        cmd = [self.veriton_eval] + base_args + [f"--func={fn}"] + m["args"] + [path]
        ep, terr = run_eval(cmd)
        if terr is not None:
          return terr
        eout = ep.stdout + ("\n" + ep.stderr if ep.stderr else "")
        outcome, erets, ret_poison = _parse_eval_single_output(eout)
        if ep.returncode != 0 or outcome != "OK" or ret_poison != "yes":
          return (
            f"veriton-exec <-> veriton-eval cross-check failed on @{fn} "
            f"(Poison return counterexample)!\nCommand: {' '.join(cmd)}\n"
            f"Expected exit=0, Outcome: OK, Return poison: yes; "
            f"got exit={ep.returncode}, outcome={outcome!r}, poison={ret_poison!r}\nOutput:\n{eout}"
          )
        for ridx, z3_val in m["rets"].items():
          if ridx not in erets:
            return (
              f"veriton-exec <-> veriton-eval missing poison ret_{ridx} on @{fn}\n"
              f"Command: {' '.join(cmd)}\nOutput:\n{eout}"
            )
          if not _canonical_equal(_canonical_value(z3_val), _canonical_value(erets[ridx])):
            return (
              f"veriton-exec <-> veriton-eval poison return mismatch on @{fn} ret_{ridx}!\n"
              f"Command: {' '.join(cmd)}\n"
              f"veriton-exec: {z3_val!r}\nveriton-eval: {erets[ridx]!r}\nOutput:\n{eout}"
            )
    return None

  def execute(self, test, litConfig):
    path = test.getSourcePath()
    dirs = _parse_directives(path)
    if dirs["has_run"] or path.endswith(".test"):
      return super().execute(test, litConfig)
    # Honor standard lit REQUIRES / UNSUPPORTED / XFAIL directives on declarative tests.
    lit_res = lit.TestRunner.parseIntegratedTestScript(test, require_script=False)
    if isinstance(lit_res, lit.Test.Result):
      return lit_res
    if dirs["bad_directives"]:
      return (
        lit.Test.FAIL,
        f"Malformed or duplicate directive(s) in {path}:\n  " + "\n  ".join(dirs["bad_directives"]),
      )
    if dirs["unknown_directives"]:
      return (
        lit.Test.FAIL,
        f"Unrecognized declarative directive(s) in {path}: {', '.join(dirs['unknown_directives'])}",
      )

    # Declarative veriton-exec test (*.exec.mlir)
    if path.endswith(".exec.mlir"):
      disallowed = []
      if dirs["expected_error"] is not None:
        disallowed.append("ERROR:")
      if dirs["passes"] is not None:
        disallowed.append("PASSES:")
      if dirs["check_axis"]:
        disallowed.append("CHECK-AXIS-INFO")
      if dirs["expected_eval"] is not None:
        disallowed.append("EXPECT-EVAL:")
      if disallowed:
        return (
          lit.Test.FAIL,
          f"Unsupported directive(s) for .exec.mlir test {path}: {', '.join(disallowed)}",
        )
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
      has_check_ub = _has_bool_flag(dirs["test_args"], "check-ub")
      has_check_poison = _has_bool_flag(dirs["test_args"], "check-poison")
      expect_fail = (
        any("Status: Always UB" in c for c in dirs["checks"])
        or (has_check_ub and any("Status: UB reachable" in c for c in dirs["checks"]))
        or (has_check_poison and any("Return poison: reachable" in c for c in dirs["checks"]))
      )
      expected_rc = 1 if expect_fail else 0
      if proc.returncode != expected_rc:
        return (
          lit.Test.FAIL,
          f"Command: {' '.join(cmd)}\nExpected exit={expected_rc}, got {proc.returncode}\nOutput:\n{out}",
        )
      if not dirs["skip_eval_crosscheck"]:
        cc_err = self._crosscheck_exec_with_eval(path, dirs, out)
        if cc_err is not None:
          return lit.Test.FAIL, cc_err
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
      ok_clean = dirs["check_axis"] or (
        "0 failed-to-prove transformations" in out and "0 Veriton errors" in out
      )
      if proc.returncode != 1 or not ok_banner or not ok_sub or not ok_clean:
        return (
          lit.Test.FAIL,
          f"Command: {' '.join(cmd)}\n"
          f"Expected exit=1, zero failed-to-prove/errors, and ERROR substring: {dirs['expected_error']!r}\n"
          f"Actual exit={proc.returncode}\nOutput:\n{out}",
        )
    elif any("UNKNOWN:" in c or "VERITON_ERROR:" in c for c in dirs["checks"]):
      if proc.returncode != 2:
        return (
          lit.Test.FAIL,
          f"Command: {' '.join(cmd)}\nExpected exit=2 for UNKNOWN/VERITON_ERROR check\n"
          f"Actual exit={proc.returncode}\nOutput:\n{out}",
        )
    else:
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
      ta = dirs["test_args"]
      i = 0
      while i < len(ta):
        a = ta[i]
        if a.startswith("--unroll="):
          eval_cmd.append(f"--unroll={int(a.split('=', 1)[1]) + 4}")
        elif a == "--unroll" and i + 1 < len(ta):
          eval_cmd.append(f"--unroll={int(ta[i + 1]) + 4}")
          i += 1
        elif a.startswith(("--src-unroll=", "--tgt-unroll=", "--func=")):
          eval_cmd.append(a)
        elif a in ("--src-unroll", "--tgt-unroll", "--func") and i + 1 < len(ta):
          eval_cmd.extend([a, ta[i + 1]])
          i += 1
        i += 1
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
      try:
        ep = subprocess.run(eval_cmd, capture_output=True, text=True, timeout=15)
      except subprocess.TimeoutExpired:
        return lit.Test.FAIL, f"veriton-eval timed out running: {' '.join(eval_cmd)}"
      eout = ep.stdout + ("\n" + ep.stderr if ep.stderr else "")
      exp_eval_rc = _expected_eval_returncode(dirs["expected_eval"])
      rc_mismatch = exp_eval_rc is not None and ep.returncode != exp_eval_rc
      if dirs["expected_eval"] not in eout or rc_mismatch:
        return (
          lit.Test.FAIL,
          f"veriton-eval cross-check failed!\n"
          f"Command: {' '.join(eval_cmd)}\n"
          f"Expected substring: {dirs['expected_eval']!r} (exit={exp_eval_rc})\n"
          f"Actual exit={ep.returncode}\nOutput:\n{eout}",
        )

    return lit.Test.PASS, ""
