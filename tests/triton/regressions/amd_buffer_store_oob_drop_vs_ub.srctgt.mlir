// Upstream Triton regression: test/TritonGPU/amd/amd-convert-buffer-ops.mlir
// Replacing amdg.buffer_store (silently drops OOB stores) with tt.store introduces OOB write UB.
// ERROR: Source is more defined than target
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%ptr: !tt.ptr<i32>, %offs: tensor<4xi32, #blocked>, %val: tensor<4xi32, #blocked>) {
    %c16 = arith.constant 16 : i32
    %desc = amdg.make_buffer_desc %ptr, %c16 : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    amdg.buffer_store %val, %desc[%offs] : !amdg.buffer_desc<i32> -> tensor<4xi32, #blocked>
    tt.return
  }

  tt.func public @tgt(%ptr: !tt.ptr<i32>, %offs: tensor<4xi32, #blocked>, %val: tensor<4xi32, #blocked>) {
    %bp = tt.splat %ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %bp, %offs : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    tt.store %ptrs, %val : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
