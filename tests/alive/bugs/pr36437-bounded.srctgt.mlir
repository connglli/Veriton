// Ported from Alive2: alive-tv/bugs/pr36437-bounded.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [1], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%b: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c16 = arith.constant 16 : i32
    tt.store %b, %c2 : !tt.ptr<i32>
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %s3 = tt.splat %c3 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %s3, %a : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_body(%c0 : i32)
  ^for_body(%d05: i32):
    %v1 = tt.load %b : !tt.ptr<i32>
    %andv = arith.andi %v1, %d05 : i32
    tt.store %b, %andv : !tt.ptr<i32>
    %v2t = ttg.local_load %a : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v2 = tt.unsplat %v2t : tensor<1xi32, #blocked>
    %sext = arith.shli %v2, %c16 : i32
    %conv3 = arith.shrsi %sext, %c16 : i32
    %sub = arith.addi %conv3, %cm1 overflow<nsw> : i32
    %subt = tt.splat %sub : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %subt, %a : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %cmp = arith.cmpi eq, %sub, %c1 : i32
    cf.cond_br %cmp, ^for_end, ^for_body(%cm1 : i32)
  ^for_end:
    %v3 = tt.load %b : !tt.ptr<i32>
    tt.return %v3 : i32
  }
  tt.func public @tgt(%b: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c16 = arith.constant 16 : i32
    tt.store %b, %c2 : !tt.ptr<i32>
    %a = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %s3 = tt.splat %c3 : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %s3, %a : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    cf.br ^for_body(%c0, %c0 : i32, i32)
  ^for_body(%phiofops: i32, %d05: i32):
    %v1 = tt.load %b : !tt.ptr<i32>
    tt.store %b, %phiofops : !tt.ptr<i32>
    %v2t = ttg.local_load %a : !ttg.memdesc<1xi32, #shared, #smem, mutable> -> tensor<1xi32, #blocked>
    %v2 = tt.unsplat %v2t : tensor<1xi32, #blocked>
    %sext = arith.shli %v2, %c16 : i32
    %conv3 = arith.shrsi %sext, %c16 : i32
    %sub = arith.addi %conv3, %cm1 overflow<nsw> : i32
    %subt = tt.splat %sub : i32 -> tensor<1xi32, #blocked>
    ttg.local_store %subt, %a : tensor<1xi32, #blocked> -> !ttg.memdesc<1xi32, #shared, #smem, mutable>
    %cmp = arith.cmpi eq, %sub, %c1 : i32
    cf.cond_br %cmp, ^for_end, ^for_body(%v1, %cm1 : i32, i32)
  ^for_end:
    %v3 = tt.load %b : !tt.ptr<i32>
    tt.return %v3 : i32
  }
}
