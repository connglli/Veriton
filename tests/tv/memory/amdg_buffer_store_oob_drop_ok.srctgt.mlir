// Sound: amdg.buffer_store at negative (unsigned OOB) offset is dropped with no memory write.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [4], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 4 : i32} {
  tt.func public @src(%base: !tt.ptr<i32>, %val: tensor<4xi32, #blocked>) {
    %neg1 = arith.constant dense<-1> : tensor<4xi32, #blocked>
    amdg.buffer_store %val, %base[%neg1] : !tt.ptr<i32> -> tensor<4xi32, #blocked>
    tt.return
  }
  tt.func public @tgt(%base: !tt.ptr<i32>, %val: tensor<4xi32, #blocked>) {
    tt.return
  }
}
