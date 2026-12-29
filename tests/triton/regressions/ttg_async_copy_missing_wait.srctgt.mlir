// Upstream Triton regression: test/TritonGPU/loop-pipeline-combine-waits.mlir
// Removing ttg.async_wait before reading the shared-memory destination of an async copy causes UB.
// ERROR: Source is more defined than target
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32} {
  tt.func public @src(%ptr: tensor<4x!tt.ptr<i32>, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<4x!tt.ptr<i32>, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %grp = ttg.async_commit_group tokens %tok
    ttg.async_wait %grp {num = 0 : i32}
    %val = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return %val : tensor<4xi32, #blocked>
  }

  tt.func public @tgt(%ptr: tensor<4x!tt.ptr<i32>, #blocked>) -> tensor<4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<4x!tt.ptr<i32>, #blocked> -> !ttg.memdesc<4xi32, #shared, #smem, mutable>
    %grp = ttg.async_commit_group tokens %tok
    %val = ttg.local_load %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable> -> tensor<4xi32, #blocked>
    ttg.async_wait %grp {num = 0 : i32}
    ttg.local_dealloc %buf : !ttg.memdesc<4xi32, #shared, #smem, mutable>
    tt.return %val : tensor<4xi32, #blocked>
  }
}
