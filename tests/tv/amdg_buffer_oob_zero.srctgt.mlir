// AMDGPU buffer_load returns 0 on negative (unsigned OOB) offset, unlike tt.load.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %neg1 = arith.constant dense<-1> : tensor<4xi32, #blocked>
    %sp = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked>
    %ptrs = tt.addptr %sp, %neg1 : tensor<4x!tt.ptr<i32>, #blocked>, tensor<4xi32, #blocked>
    %v = tt.load %ptrs : tensor<4x!tt.ptr<i32>, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
  tt.func public @tgt(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %neg1 = arith.constant dense<-1> : tensor<4xi32, #blocked>
    %v = amdg.buffer_load %base[%neg1] : !tt.ptr<i32> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
