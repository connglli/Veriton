// Verifies veriton-eval parser hardening, entry arg-hint UB, approxHit bailout,
// CTensorDesc return formatting, veriton-exec exit precedence, and AxisInfo --smt-dump/--smt-stats.
//
// 1. Parser hardening: empty --mem, i32 grid overflow, trailing comma, bogus ellipsis, E4M3FN inf, decimal 010.
// RUN: bash -c '%veriton-eval --eval --func=id_i32 --mem=0x1000= %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --func=id_i32 --program-id=2147483647 %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --func=id_vec --arg=0="[1, 2,]" %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --func=id_vec --arg=0="[1, bad...tok]" %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --func=id_fp8 --arg=0=inf %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval --func=id_i32 --arg=0=012 %s | grep -q "ret_0 = 0xc"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=id_i32 --arg=0=3 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Outcome: UB"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=reassoc_fn --arg=0=1.0 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_APPROX"'
// RUN: bash -c 'out=$(%veriton-eval --func=cont_vec %s %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "DISAGREE_EQUAL"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=poison_desc %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck --passes=canonicalize --func=poison_desc %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported\|cannot"'
//
// 2. Unsupported pointer pointee (!tt.ptr<i128>) rejected cleanly with exit 2.
// RUN: bash -c '%veriton-eval --eval --func=ptr_i128 %s >/dev/null 2>&1; test $? -eq 2'
//
// 3. Entry arg hints: src hint violated -> exit 3 (DISAGREE_SRC_UB); tgt hint strengthened -> exit 1 (CONFIRMED_UB).
// RUN: bash -c 'out=$(%veriton-eval --func=id_i32 --arg=0=3 %s %s); rc=$?; test "$rc" -eq 3 && echo "$out" | grep -q "DISAGREE_SRC_UB"'
// RUN: bash -c 'out=$(%veriton-eval --func=reassoc_fn --arg=0=1.0 %s %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_APPROX"'
// RUN: bash -c 'out=$(%veriton-eval --arg=0="[1, 2, 3, 4]" %S/../tv/triton/arg_hint_strengthen_bug.srctgt.mlir); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_UB"'
//
// 4. CTensorDesc return formatting includes shape and strides.
// RUN: bash -c '%veriton-eval --eval --func=make_desc --arg=0=0x10000 %s | grep -q "shape=\[0x4\], strides=\[0x1\]"'
//
// 5. veriton-exec exit precedence: Always UB (fail=1) takes precedence over UNKNOWN (err=2).
// RUN: bash -c '%veriton-exec %s >/dev/null 2>&1; test $? -eq 1'
//
// 6. veriton-tv --check-axis-info supports --smt-stats and --smt-dump (including --json z3_stats).
// RUN: bash -c '%veriton-tv --check-axis-info --func=id_i32 --smt-stats --smt-dump --json %s | python3 -c "import json,sys; d=json.load(sys.stdin); r=d[\"results\"][0]; assert r[\"status\"]==\"correct\" and \"smt_stats\" in r and \"z3_stats\" in r[\"smt_stats\"] and len(r[\"smt_queries\"])>=1"'
module {
  tt.func public @id_i32(%x: i32 {tt.divisibility = 4 : i32}) -> i32 {
    tt.return %x : i32
  }

  tt.func public @id_vec(%v: tensor<4xi32>) -> tensor<4xi32> {
    tt.return %v : tensor<4xi32>
  }

  tt.func public @id_fp8(%x: f8E4M3FN) -> f8E4M3FN {
    tt.return %x : f8E4M3FN
  }

  tt.func public @ptr_i128(%p: !tt.ptr<i128>) -> !tt.ptr<i128> {
    tt.return %p : !tt.ptr<i128>
  }

  tt.func public @reassoc_fn(%x: f32) -> f32 {
    %r = arith.addf %x, %x fastmath<reassoc> : f32
    tt.return %r : f32
  }

  tt.func public @always_ub(%x: i32) -> i32 {
    %z = arith.constant 0 : i32
    %q = arith.divsi %x, %z : i32
    tt.return %q : i32
  }

  tt.func public @make_desc(%p: !tt.ptr<f32>) -> !tt.tensordesc<4xf32> {
    %c4 = arith.constant 4 : i32
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %p, [%c4], [%c1] : !tt.ptr<f32>, !tt.tensordesc<4xf32>
    tt.return %d : !tt.tensordesc<4xf32>
  }

  tt.func public @cont_vec(%v: tensor<4xi32> {tt.contiguity = dense<4> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>}) -> tensor<4xi32> {
    tt.return %v : tensor<4xi32>
  }

  tt.func public @poison_desc() -> !tt.tensordesc<4xf32> {
    %d = ub.poison : !tt.tensordesc<4xf32>
    tt.return %d : !tt.tensordesc<4xf32>
  }
}
