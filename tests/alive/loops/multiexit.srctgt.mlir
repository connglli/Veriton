// Ported from Alive2: alive-tv/loops/multiexit.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c5 = arith.constant 5 : i32
    %i = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %r = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %z = tt.splat %c0 : i32 -> tensor<1xi32, #blocked>
    %o = tt.splat %c1 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %z, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    ttg.local_store %o, %r : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^header
  ^header:
    %v0t = ttg.local_load %i : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v0 = tt.unsplat %v0t : tensor<1xi32, #blocked>
    %inc = arith.addi %v0, %c1 : i32
    %inct = tt.splat %inc : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inct, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %cmp = arith.cmpi sge, %inc, %c5 : i32
    cf.cond_br %cmp, ^unreach, ^if_cont
  ^if_cont:
    %cmp2 = arith.cmpi sge, %inc, %c3 : i32
    cf.cond_br %cmp2, ^exit, ^if_end
  ^if_end:
    %v1t = ttg.local_load %r : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v1 = tt.unsplat %v1t : tensor<1xi32, #blocked>
    %inc1 = arith.addi %v1, %c1 : i32
    %inc1t = tt.splat %inc1 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inc1t, %r : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^header
  ^unreach:
    cf.br ^header
  ^exit:
    %v2t = ttg.local_load %r : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v2 = tt.unsplat %v2t : tensor<1xi32, #blocked>
    tt.return %v2 : i32
  }
  tt.func public @tgt() -> i32 {
    %c2 = arith.constant 2 : i32
    tt.return %c2 : i32
  }
}
