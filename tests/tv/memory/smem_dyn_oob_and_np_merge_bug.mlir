// Verifies SMEM dynamic per-dimension OOB checking, MemDescVal poison preservation across scf.if,
// and merging a base MemDesc with a MemDesc subslice across scf.if.
// RUN: %veriton-exec --func=dyn_index_neg_oob --arg=0=-1 %s | grep -q "Return poison: reachable"
// RUN: not %veriton-exec --func=merge_poison_memdesc --arg=0=0 %s | grep -q "Status: Always UB"
// RUN: %veriton-exec --func=merge_base_and_subslice --arg=0=1 %s | grep -q "Status: UB-free"
#blocked2d = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared2d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dyn_index_neg_oob(%idx: i32) -> tensor<4x4xi32, #blocked2d> {
    %v = arith.constant dense<7> : tensor<4x4xi32, #blocked2d>
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable>
    %s0 = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    ttg.local_store %v, %s0 : tensor<4x4xi32, #blocked2d> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    %sx = ttg.memdesc_index %buf[%idx] : !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    %ld = ttg.local_load %sx : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable> -> tensor<4x4xi32, #blocked2d>
    tt.return %ld : tensor<4x4xi32, #blocked2d>
  }

  tt.func public @merge_poison_memdesc(%c: i1) -> tensor<4x4xi32, #blocked2d> {
    %v = arith.constant dense<7> : tensor<4x4xi32, #blocked2d>
    %c0 = arith.constant 0 : i32
    %p = ub.poison : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable>
    %s0 = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    ttg.local_store %v, %s0 : tensor<4x4xi32, #blocked2d> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    %sel = scf.if %c -> (!ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>) {
      %ok = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
      scf.yield %ok : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    } else {
      %bad = ttg.memdesc_index %buf[%p] : !ttg.memdesc<2x4x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
      scf.yield %bad : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    }
    %ld = ttg.local_load %sel : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable> -> tensor<4x4xi32, #blocked2d>
    tt.return %ld : tensor<4x4xi32, #blocked2d>
  }

  tt.func public @merge_base_and_subslice(%c: i1) -> tensor<4x4xi32, #blocked2d> {
    %v = arith.constant dense<5> : tensor<4x4xi32, #blocked2d>
    %buf = ttg.local_alloc %v : (tensor<4x4xi32, #blocked2d>) -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    %sel = scf.if %c -> (!ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>) {
      %sub = ttg.memdesc_subslice %buf[0, 0] : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
      scf.yield %sub : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    } else {
      scf.yield %buf : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable>
    }
    %ld = ttg.local_load %sel : !ttg.memdesc<4x4xi32, #shared2d, #smem, mutable> -> tensor<4x4xi32, #blocked2d>
    tt.return %ld : tensor<4x4xi32, #blocked2d>
  }
}
