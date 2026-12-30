// Verify SMT control-flow, hint, and diagnostic hardening:
// 1. scf.execute_region with cf.br self-loop enters CFG executor cleanly.
// 2. Dead fastmath<fast> op after an over-bound loop reports unroll bound rather
//    than spurious "Approximations used".
// 3. Partial unroll-bound hit inside scf.if followed by dead fastmath<nsz> store
//    cancels guardActive(%c) syntactically and avoids spurious Unknown.
// 4. Splatted and constant non-zero fastmath<nsz> floats pass --check-axis-info
//    in both veriton-tv and veriton-eval without spurious Unknown/EVAL_APPROX.
// 5. veriton-exec reports UNSAT preconditions cleanly when --arg conflicts with
//    parameter hints, omits ret_0 from UB counterexamples, notes "within unroll
//    bound" on bounded loops, and accepts signed negative multiples for
//    non-power-of-two tt.divisibility.
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --unroll=2 --func=cfg_self_loop %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "No terminating path within --unroll=2" && ! echo "$out" | grep -q "Unsupported op"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --unroll=2 --func=dead_approx_after_loop %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "No terminating path within --unroll=2" && ! echo "$out" | grep -q "Approximations used"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --unroll=2 --func=dead_nsz_store_after_if %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB-free (defined executions exist, within unroll bound)"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-tv --check-axis-info --func=nsz_splat_and_const %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "All checked AxisInfo facts are sound!"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --check-axis-info --func=nsz_splat_and_const %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "AXISINFO_CONCRETE_OK"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --func=div4_fn --arg=0=1 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "Preconditions are unsatisfiable"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --func=always_ub_ret %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Status: Always UB" && ! echo "$out" | grep -q "ret_0"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --unroll=2 --func=bounded_loop_fn %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB-free (defined executions exist, within unroll bound)"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-exec --check-ub --func=div6_fn --arg=0=-6 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB-free"'
// RUN: bash -c 'set -o pipefail; out=$(%veriton-eval --eval --func=div6_fn --arg=0=-6 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Outcome: OK"'

module {
  tt.func public @cfg_self_loop(%n: i32) -> i32 {
    %r = scf.execute_region -> i32 {
      cf.br ^loop
    ^loop:
      cf.br ^loop
    }
    tt.return %r : i32
  }

  tt.func public @dead_approx_after_loop(%x: f32) -> f32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %x) -> (f32) : i32 {
      scf.yield %a : f32
    }
    %y = arith.addf %acc, %x fastmath<fast> : f32
    tt.return %y : f32
  }

  tt.func public @dead_nsz_store_after_if(%c: i1, %p: !tt.ptr<f32>, %x: f32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    scf.if %c {
      scf.for %i = %c0 to %c10 step %c1 : i32 {
        scf.yield
      }
      %z = arith.addf %x, %x fastmath<nsz> : f32
      tt.store %p, %z : !tt.ptr<f32>
    }
    tt.return
  }

  tt.func public @nsz_splat_and_const(%x: f32) -> (tensor<4xf32>, tensor<4xf32>) {
    %s0 = arith.addf %x, %x fastmath<nsz> : f32
    %splat = tt.splat %s0 : f32 -> tensor<4xf32>
    %c1 = arith.constant dense<1.0> : tensor<4xf32>
    %c2 = arith.addf %c1, %c1 fastmath<nsz> : tensor<4xf32>
    tt.return %splat, %c2 : tensor<4xf32>, tensor<4xf32>
  }

  tt.func public @div4_fn(%x: i32 {tt.divisibility = 4 : i32}) -> i32 {
    tt.return %x : i32
  }

  tt.func public @always_ub_ret(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %q = arith.divsi %x, %c0 : i32
    tt.return %q : i32
  }

  tt.func public @bounded_loop_fn(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %sum = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %na = arith.addi %a, %i : i32
      scf.yield %na : i32
    }
    tt.return %sum : i32
  }

  tt.func public @div6_fn(%x: i32 {tt.divisibility = 6 : i32}) -> i32 {
    %c3 = arith.constant 3 : i32
    %r = arith.remsi %x, %c3 : i32
    tt.return %r : i32
  }
}
