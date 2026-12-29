// Upstream Triton regression: test/Triton/loop_cse.mlir (@tcgen05_fence_global_loads)
// Reusing an earlier global load after an intervening aliasing store returns stale data.
// ERROR: Value mismatch
module {
  tt.func public @src(%ptr: !tt.ptr<i32>, %val: i32) -> (i32, i32) {
    %x = tt.load %ptr : !tt.ptr<i32>
    tt.store %ptr, %val : !tt.ptr<i32>
    %z = tt.load %ptr : !tt.ptr<i32>
    tt.return %x, %z : i32, i32
  }

  tt.func public @tgt(%ptr: !tt.ptr<i32>, %val: i32) -> (i32, i32) {
    %x = tt.load %ptr : !tt.ptr<i32>
    tt.store %ptr, %val : !tt.ptr<i32>
    tt.return %x, %x : i32, i32
  }
}
