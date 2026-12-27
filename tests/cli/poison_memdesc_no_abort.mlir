// Verify ub.poison of !ttg.memdesc fails cleanly with exit 2 instead of aborting
// via std::bad_variant_access in SMT or Eval.
// RUN: bash -c '%veriton-tv %s %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-exec %s >/dev/null 2>&1; test $? -eq 2'
// RUN: bash -c '%veriton-eval --eval %s >/dev/null 2>&1; test $? -eq 2'
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  tt.func public @poison_memdesc() {
    %0 = ub.poison : !ttg.memdesc<4x4xf16, #shared, #smem, mutable>
    %1 = ttg.memdesc_subslice %0 [0, 0] : !ttg.memdesc<4x4xf16, #shared, #smem, mutable> -> !ttg.memdesc<4x4xf16, #shared, #smem, mutable>
    tt.return
  }
}
