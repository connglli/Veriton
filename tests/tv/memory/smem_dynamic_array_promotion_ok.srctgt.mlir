// Sound: 16-stage 4x4 (256-elem) SMEM buffer promotes lazily to compact Array(bv8, bv32)
// and merges cleanly across scf.if.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%c: i1, %stage: i32, %a: i32, %b: i32) -> tensor<4x4xi32, #blocked> {
    %c15 = arith.constant 15 : i32
    %s = arith.andi %stage, %c15 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<16x4x4xi32, #shared, #smem, mutable>
    %view = ttg.memdesc_index %buf[%s] : !ttg.memdesc<16x4x4xi32, #shared, #smem, mutable> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    scf.if %c {
      %ta = tt.splat %a : i32 -> tensor<4x4xi32, #blocked>
      ttg.local_store %ta, %view : tensor<4x4xi32, #blocked> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    } else {
      %tb = tt.splat %b : i32 -> tensor<4x4xi32, #blocked>
      ttg.local_store %tb, %view : tensor<4x4xi32, #blocked> -> !ttg.memdesc<4x4xi32, #shared, #smem, mutable>
    }
    %out = ttg.local_load %view : !ttg.memdesc<4x4xi32, #shared, #smem, mutable> -> tensor<4x4xi32, #blocked>
    tt.return %out : tensor<4x4xi32, #blocked>
  }
  tt.func public @tgt(%c: i1, %stage: i32, %a: i32, %b: i32) -> tensor<4x4xi32, #blocked> {
    %sel = arith.select %c, %a, %b : i32
    %out = tt.splat %sel : i32 -> tensor<4x4xi32, #blocked>
    tt.return %out : tensor<4x4xi32, #blocked>
  }
}
