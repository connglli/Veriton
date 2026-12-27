// Sound: 4-stage 16x16 (1024-elem) SMEM buffer indexed dynamically via memdesc_index
// verifies rapidly via factored strided indexing (4 candidates/elem instead of 1024).
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%stage: i32, %v: i32) -> tensor<16x16xi32, #blocked> {
    %c3 = arith.constant 3 : i32
    %s = arith.andi %stage, %c3 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x16x16xi32, #shared, #smem, mutable>
    %view = ttg.memdesc_index %buf[%s] : !ttg.memdesc<4x16x16xi32, #shared, #smem, mutable> -> !ttg.memdesc<16x16xi32, #shared, #smem, mutable>
    %tile = tt.splat %v : i32 -> tensor<16x16xi32, #blocked>
    ttg.local_store %tile, %view : tensor<16x16xi32, #blocked> -> !ttg.memdesc<16x16xi32, #shared, #smem, mutable>
    %out = ttg.local_load %view : !ttg.memdesc<16x16xi32, #shared, #smem, mutable> -> tensor<16x16xi32, #blocked>
    tt.return %out : tensor<16x16xi32, #blocked>
  }
  tt.func public @tgt(%stage: i32, %v: i32) -> tensor<16x16xi32, #blocked> {
    %tile = tt.splat %v : i32 -> tensor<16x16xi32, #blocked>
    tt.return %tile : tensor<16x16xi32, #blocked>
  }
}
