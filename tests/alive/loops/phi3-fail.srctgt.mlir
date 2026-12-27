// Ported from Alive2: alive-tv/loops/phi3-fail.srctgt.ll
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
    %true = arith.constant true
    %false = arith.constant false
    %i = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %z = tt.splat %c0 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %z, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^header(%c0 : i32)
  ^header(%ph: i32):
    %inc = arith.addi %ph, %c1 : i32
    %inct = tt.splat %inc : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inct, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %cmp2 = arith.cmpi sge, %inc, %c3 : i32
    cf.cond_br %cmp2, ^a, ^b
  ^a:
    cf.br ^if_cont(%true : i1)
  ^b:
    cf.br ^if_cont(%false : i1)
  ^if_cont(%ph2: i1):
    cf.cond_br %ph2, ^exit, ^header(%inc : i32)
  ^exit:
    %lt = ttg.local_load %i : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %l = tt.unsplat %lt : tensor<1xi32, #blocked>
    tt.return %l : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 2 : i32
    tt.return %c : i32
  }
}
