// Sound: out-of-bounds dynamic memdesc_index yields poison on local_load (refinable to any value).
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%x: i32, %v: i32) -> tensor<4x4xi32, #blocked> {
    %c4 = arith.constant 4 : i32
    %oob = arith.ori %x, %c4 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable>
    %view = ttg.memdesc_index %buf[%oob] : !ttg.memdesc<4x4x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %tile = tt.splat %v : i32 -> tensor<4x4xi32, #blocked>
    ttg.local_store %tile, %view : tensor<4x4xi32, #blocked> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    %out = ttg.local_load %view : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> tensor<4x4xi32, #blocked>
    tt.return %out : tensor<4x4xi32, #blocked>
  }
  tt.func public @tgt(%x: i32, %v: i32) -> tensor<4x4xi32, #blocked> {
    %z = arith.constant dense<0> : tensor<4x4xi32, #blocked>
    tt.return %z : tensor<4x4xi32, #blocked>
  }
}
