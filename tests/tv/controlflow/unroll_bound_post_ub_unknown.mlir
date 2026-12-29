// Verify UB occurring after a loop hits --unroll is masked by hitUnrollBound
// across structured loops, SMEM/MemoryState UB, CFG blocks, veriton-tv,
// veriton-tv --check-axis-info, and veriton-exec (never turning bound-hit into
// false-negative Correct or false-positive Always UB / target UB).
// RUN: bash -c 'out=$(%veriton-tv --unroll=8 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "exceed unroll bound"'
// RUN: bash -c 'out=$(%veriton-tv --unroll=12 %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --unroll=8 --check-axis-info --func=bad_axis_post_bound %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "exceed unroll bound"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=8 --func=ub_free_cfg %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "No terminating path within --unroll=8"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=4 --func=smem_post_bound_uaf %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "No terminating path within --unroll=4"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=4 --func=pre_bound_ub %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Status: Always UB"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=8 --func=load_then_long_loop %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "All non-UB executions exceed --unroll=8"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=12 --func=load_then_long_loop %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB reachable"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=8 --func=cond_div_then_long_loop %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "All non-UB executions exceed --unroll=8" && echo "$out" | grep -q "UB counterexample:"'
// RUN: bash -c 'out=$(%veriton-exec --unroll=8 --check-ub --func=cond_div_then_long_loop %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "UB counterexample:"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @src(%%x: i32) -> i32 { %%c2 = arith.constant 2 : i32 %%r = arith.divsi %%x, %%c2 : i32 tt.return %%r : i32 } tt.func @tgt(%%x: i32) -> i32 { cf.br ^bb1 ^bb1: %%c0 = arith.constant 0 : i32 %%c1 = arith.constant 1 : i32 %%c8 = arith.constant 8 : i32 %%c10 = arith.constant 10 : i32 %%acc = scf.for %%i = %%c0 to %%c10 step %%c1 iter_args(%%a = %%c0) -> (i32) : i32 { %%n = arith.addi %%a, %%c1 : i32 scf.yield %%n : i32 } %%d = arith.subi %%acc, %%c8 : i32 %%r = arith.divsi %%x, %%d : i32 tt.return %%r : i32 } }" | %veriton-tv --unroll=8 -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "exceed unroll bound"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @src(%%x: i32) -> i32 { %%c0 = arith.constant 0 : i32 %%c1 = arith.constant 1 : i32 %%c4 = arith.constant 4 : i32 %%c10 = arith.constant 10 : i32 %%acc = scf.while (%%a = %%c0) : (i32) -> i32 { %%lt = arith.cmpi slt, %%a, %%c10 : i32 scf.condition(%%lt) %%a : i32 } do { ^bb0(%%a: i32): %%n = arith.addi %%a, %%c1 : i32 scf.yield %%n : i32 } %%d = arith.subi %%acc, %%c4 : i32 %%r = arith.divsi %%x, %%d : i32 tt.return %%r : i32 } tt.func @tgt(%%x: i32) -> i32 { %%c999 = arith.constant 999 : i32 tt.return %%c999 : i32 } }" | %veriton-tv --unroll=4 -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "exceed unroll bound"'
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c10 = arith.constant 10 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    %denom = arith.subi %acc, %c8 : i32
    %res = arith.divsi %x, %denom : i32
    tt.return %res : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c999 = arith.constant 999 : i32
    tt.return %c999 : i32
  }

  tt.func public @bad_axis_post_bound(%x: i32) -> i32 {
    %bad = arith.addi %x, %x {tt.divisibility = 16 : i32} : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c10 = arith.constant 10 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    %denom = arith.subi %acc, %c8 : i32
    %res = arith.divsi %bad, %denom : i32
    tt.return %res : i32
  }

  tt.func public @ub_free_cfg(%x: i32) -> i32 {
    cf.br ^bb1
  ^bb1:
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c10 = arith.constant 10 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    %denom = arith.subi %acc, %c8 : i32
    %res = arith.divsi %x, %denom : i32
    tt.return %res : i32
  }

  tt.func public @smem_post_bound_uaf() -> tensor<4xi32, #blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %c10 = arith.constant 10 : i32
    %z = arith.constant dense<0> : tensor<4xi32, #blocked>
    %m = ttg.local_alloc %z : (tensor<4xi32, #blocked>) -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %c0) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    %eq4 = arith.cmpi eq, %acc, %c4 : i32
    scf.if %eq4 {
      ttg.local_dealloc %m : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    }
    %v = ttg.local_load %m : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }

  tt.func public @pre_bound_ub(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %bad = arith.divsi %x, %c0 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %bad) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %acc : i32
  }

  tt.func public @load_then_long_loop(%p: !tt.ptr<i32>) -> i32 {
    %v = tt.load %p : !tt.ptr<i32>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %v) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %acc : i32
  }

  tt.func public @cond_div_then_long_loop(%x: i32) -> i32 {
    %q = arith.divsi %x, %x : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %acc = scf.for %i = %c0 to %c10 step %c1 iter_args(%a = %q) -> (i32) : i32 {
      %n = arith.addi %a, %c1 : i32
      scf.yield %n : i32
    }
    tt.return %acc : i32
  }
}
