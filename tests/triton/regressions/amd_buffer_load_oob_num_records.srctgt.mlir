// Upstream Triton regression: AMDGPU buffer_load num_records bounds check
// Setting num_records smaller than the accessed byte span masks valid elements to 0.
// ERROR: Value mismatch
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @src(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %sb = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %p = tt.addptr %sb, %r : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %v = tt.load %p : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }

  tt.func public @tgt(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %c8 = arith.constant 8 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %c8 : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %v = amdg.buffer_load %desc[%r] : !amdg.buffer_desc<i32> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
