// Ported from Alive2: alive-tv/loops/simple-fail.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %r = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %z = tt.splat %c0 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %z, %r : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_cond(%c0 : i32)
  ^for_cond(%i: i32):
    %cmp = arith.cmpi slt, %i, %c2 : i32
    cf.cond_br %cmp, ^for_body, ^for_end
  ^for_body:
    %v0t = ttg.local_load %r : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v0 = tt.unsplat %v0t : tensor<1xi32, #blocked>
    %inc = arith.addi %v0, %c1 : i32
    %inct = tt.splat %inc : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inct, %r : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %inc1 = arith.addi %i, %c1 : i32
    cf.br ^for_cond(%inc1 : i32)
  ^for_end:
    %v1t = ttg.local_load %r : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v1 = tt.unsplat %v1t : tensor<1xi32, #blocked>
    tt.return %v1 : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 0 : i32
    tt.return %c : i32
  }
}
