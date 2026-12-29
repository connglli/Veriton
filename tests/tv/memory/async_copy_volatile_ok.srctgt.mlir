// Verify lowering a volatile tt.load to a volatile ttg.async_copy_global_to_local
// verifies cleanly in both SMT and concrete evaluation.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=0x10000 %s | grep -q "DISAGREE_EQUAL"
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @src(%p: tensor<4x4x!tt.ptr<i32>, #blocked>) -> tensor<4x4xi32, #blocked> {
    %v = tt.load %p {isVolatile = true} : tensor<4x4x!tt.ptr<i32>, #blocked>
    tt.return %v : tensor<4x4xi32, #blocked>
  }

  tt.func public @tgt(%p: tensor<4x4x!tt.ptr<i32>, #blocked>) -> tensor<4x4xi32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %tok = ttg.async_copy_global_to_local %p, %buf {isVolatile = true} : tensor<4x4x!tt.ptr<i32>, #blocked> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %c = ttg.async_commit_group
    %w = ttg.async_wait %c {num = 0 : i32}
    %v = ttg.local_load %buf : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> tensor<4x4xi32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    tt.return %v : tensor<4x4xi32, #blocked>
  }
}
