// amdg.make_buffer_desc with num_records=4 drops lanes 1..3 (offsets 4..12 bytes) to 0.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %sp = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %sp, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %v = tt.load %ptrs : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
  tt.func public @tgt(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %c4 = arith.constant 4 : i32
    %desc = amdg.make_buffer_desc %base, %c4 : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %v = amdg.buffer_load %desc[%r] : !amdg.buffer_desc<i32> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
