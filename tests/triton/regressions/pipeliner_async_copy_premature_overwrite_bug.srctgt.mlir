// Upstream Triton regression: test/TritonGPU/loop-pipeline-cuda.mlir
// Overwriting an SMEM slot with local_store before async_wait completes triggers a data-race UB.
// ERROR: Source is more defined than target
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%p: tensor<4x!tt.ptr<i32>, #blocked>, %v: tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t = ttg.async_copy_global_to_local %p, %buf : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %c = ttg.async_commit_group tokens %t
    %w = ttg.async_wait %c {num = 0 : i32}
    ttg.local_store %v, %buf : tensor<4xi32, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %r = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return %r : tensor<4xi32, #blocked>
  }

  tt.func public @tgt(%p: tensor<4x!tt.ptr<i32>, #blocked>, %v: tensor<4xi32, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %t = ttg.async_copy_global_to_local %p, %buf : tensor<4x!tt.ptr<i32>, #blocked> -> <4xi32, #shared, #smem, mutable>
    %c = ttg.async_commit_group tokens %t
    ttg.local_store %v, %buf : tensor<4xi32, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %w = ttg.async_wait %c {num = 0 : i32}
    %r = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return %r : tensor<4xi32, #blocked>
  }
}
