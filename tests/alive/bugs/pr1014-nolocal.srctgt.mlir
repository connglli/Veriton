// Ported from Alive2: alive-tv/bugs/pr1014-nolocal.srctgt.ll
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%v0_init: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c32 = arith.constant 32 : i32
    %c145 = arith.constant 145 : i32
    %c153 = arith.constant 153 : i32
    %v0 = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %vt = tt.splat %v0_init : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %vt, %v0 : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %lt = ttg.local_load %v0 : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %tmp1 = tt.unsplat %lt : tensor<1xi32, #blocked>
    %ovm = arith.andi %tmp1, %c32 : i32
    %ov3 = arith.addi %ovm, %c145 : i32
    %ov110 = arith.xori %ov3, %c153 : i32
    %hvar174 = arith.addi %ov110, %c1 : i32
    tt.return %hvar174 : i32
  }
  tt.func public @tgt(%v0_init: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c9 = arith.constant 9 : i32
    %c32 = arith.constant 32 : i32
    %v0 = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %vt = tt.splat %v0_init : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %vt, %v0 : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %lt = ttg.local_load %v0 : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %tmp1 = tt.unsplat %lt : tensor<1xi32, #blocked>
    %ovm = arith.andi %tmp1, %c32 : i32
    %ov110 = arith.ori %ovm, %c9 : i32
    %hvar174 = arith.addi %ov110, %c1 : i32
    tt.return %hvar174 : i32
  }
}
