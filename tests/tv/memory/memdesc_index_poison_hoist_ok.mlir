// Verify ttg.memdesc_index propagates poison onto the view instead of causing
// immediate UB when hoisted out of a 0-trip loop, while dereferencing the
// poison view via ttg.local_load still triggers UB.
// RUN: %veriton-tv --passes="triton-licm" %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --passes="triton-licm" --arg=0=0 --arg=1=2147483647 %s | grep -q "DISAGREE_EQUAL"
// RUN: bash -c '%veriton-eval --eval --arg=0=1 --arg=1=2147483647 %s | grep -q "Outcome: UB"'
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @memdesc_index_licm_ok(%ub: i32, %x: i32) -> tensor<4xi32, #blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %z = arith.constant dense<0> : tensor<4xi32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared, #ttg.shared_memory, mutable>
    %pidx = arith.addi %x, %c1 overflow<nsw> : i32
    %res = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %z) -> (tensor<4xi32, #blocked>) : i32 {
      %sub = ttg.memdesc_index %buf[%pidx] : !ttg.memdesc<2x4xi32, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<4xi32, #shared, #ttg.shared_memory, mutable>
      %v = ttg.local_load %sub : !ttg.memdesc<4xi32, #shared, #ttg.shared_memory, mutable> -> tensor<4xi32, #blocked>
      scf.yield %v : tensor<4xi32, #blocked>
    }
    ttg.local_dealloc %buf : !ttg.memdesc<2x4xi32, #shared, #ttg.shared_memory, mutable>
    tt.return %res : tensor<4xi32, #blocked>
  }
}
