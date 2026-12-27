// Unsound: EvalGpu local_alloc/memdesc_trans/async_copy/tmem_alloc/tmem_load mismatch confirmed by veriton-eval.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#sharedT = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%x: tensor<2x2xi32, #blocked>, %p: tensor<2x2x!tt.ptr<i32>, #blocked>) -> tensor<2x2xi32, #blocked> {
    %buf = ttg.local_alloc %x : (tensor<2x2xi32, #blocked>) -> !ttg.memdesc<2x2xi32, #shared, #smem, mutable>
    %tr = ttg.memdesc_trans %buf {order = array<i32: 1, 0>} : !ttg.memdesc<2x2xi32, #shared, #smem, mutable> -> !ttg.memdesc<2x2xi32, #sharedT, #smem, mutable>
    %ld = ttg.local_load %tr : !ttg.memdesc<2x2xi32, #sharedT, #smem, mutable> -> tensor<2x2xi32, #blocked>
    %buf2 = ttg.local_alloc : () -> !ttg.memdesc<2x2xi32, #shared, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %p, %buf2 : tensor<2x2x!tt.ptr<i32>, #blocked> -> <2x2xi32, #shared, #smem, mutable>
    %t1 = ttg.async_commit_group
    %t2 = ttg.async_wait %t1 {num = 0 : i32}
    %ld2 = ttg.local_load %buf2 : !ttg.memdesc<2x2xi32, #shared, #smem, mutable> -> tensor<2x2xi32, #blocked>
    %sum = arith.addi %ld, %ld2 : tensor<2x2xi32, #blocked>
    tt.return %sum : tensor<2x2xi32, #blocked>
  }
  tt.func public @tgt(%x: tensor<2x2xi32, #blocked>, %p: tensor<2x2x!tt.ptr<i32>, #blocked>) -> tensor<2x2xi32, #blocked> {
    %ld2 = tt.load %p : tensor<2x2x!tt.ptr<i32>, #blocked>
    %sum = arith.addi %x, %ld2 : tensor<2x2xi32, #blocked>
    tt.return %sum : tensor<2x2xi32, #blocked>
  }
}
