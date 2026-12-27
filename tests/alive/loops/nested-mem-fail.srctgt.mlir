// Ported from Alive2: alive-tv/loops/nested-mem-fail.srctgt.ll
// TEST-ARGS: --unroll=4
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
    %i = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %j = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %z = tt.splat %c0 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %z, %r : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %z, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_cond
  ^for_cond:
    %v0t = ttg.local_load %i : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v0 = tt.unsplat %v0t : tensor<1xi32, #blocked>
    %cmp = arith.cmpi slt, %v0, %c2 : i32
    cf.cond_br %cmp, ^for_body, ^for_end7
  ^for_body:
    ttg.local_store %z, %j : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_cond1
  ^for_cond1:
    %v1t = ttg.local_load %j : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v1 = tt.unsplat %v1t : tensor<1xi32, #blocked>
    %cmp2 = arith.cmpi slt, %v1, %c2 : i32
    cf.cond_br %cmp2, ^for_body3, ^for_inc5
  ^for_body3:
    %v2t = ttg.local_load %r : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v2 = tt.unsplat %v2t : tensor<1xi32, #blocked>
    %inc = arith.addi %v2, %c1 : i32
    %inct = tt.splat %inc : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inct, %r : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_inc
  ^for_inc:
    %inc4 = arith.addi %v1, %c1 : i32
    %inc4t = tt.splat %inc4 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inc4t, %j : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_cond1
  ^for_inc5:
    %inc6 = arith.addi %v0, %c1 : i32
    %inc6t = tt.splat %inc6 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inc6t, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_cond
  ^for_end7:
    %v3t = ttg.local_load %r : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v3 = tt.unsplat %v3t : tensor<1xi32, #blocked>
    tt.return %v3 : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 3 : i32
    tt.return %c : i32
  }
}
