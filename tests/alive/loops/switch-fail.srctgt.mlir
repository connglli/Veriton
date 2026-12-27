// Ported from Alive2: alive-tv/loops/switch-fail.srctgt.ll
// TEST-ARGS: --unroll=3
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %i = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %z = tt.splat %c0 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %z, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^while_body
  ^while_body:
    %v0t = ttg.local_load %i : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v0 = tt.unsplat %v0t : tensor<1xi32, #blocked>
    %inc = arith.addi %v0, %c1 : i32
    %inct = tt.splat %inc : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %inct, %i : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %is2 = arith.cmpi eq, %v0, %c2 : i32
    cf.cond_br %is2, ^foo, ^sw_chk3
  ^sw_chk3:
    %is3 = arith.cmpi eq, %v0, %c3 : i32
    cf.cond_br %is3, ^bar, ^sw_default
  ^sw_default:
    cf.br ^while_body
  ^foo:
    tt.return %c2 : i32
  ^bar:
    tt.return %c3 : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 3 : i32
    tt.return %c : i32
  }
}
