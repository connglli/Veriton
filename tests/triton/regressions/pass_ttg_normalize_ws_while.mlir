// Upstream Triton compiler pass test: test/TritonGPU/normalize-ws-while-loops.mlir (chunk 1)
// Verifies --passes=tritongpu-normalize-ws-while-loops preserves semantics (1 functions verified).
// PASSES: tritongpu-normalize-ws-while-loops
// TEST-ARGS: --unroll=4
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @keep_ws_attributes_without_clc(%run: i1, %lb: i32, %ub: i32,
                                           %step: i32) {
    %loop = scf.while (%active = %run) : (i1) -> i1 {
      scf.condition(%active) %active : i1
    } do {
    ^bb0(%active: i1):
      scf.for %i = %lb to %ub step %step : i32 {
        scf.yield
      } {tt.disallow_acc_multi_buffer, tt.warp_specialize}
      scf.yield %active : i1
    }
    tt.return
  }
}
