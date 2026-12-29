// Upstream Triton regression: test/TritonGPU/amd/amd-fold-true-predicates.mlir
// Folding a dynamic store mask to true when the predicate is not provably true causes OOB writes.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%ptr: !tt.ptr<i32>, %val: tensor<4xi32>, %n: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sn = tt.splat %n : i32 -> tensor<4xi32>
    %mask = arith.cmpi slt, %r, %sn : tensor<4xi32>
    %bp = tt.splat %ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %ptrs, %val, %mask : tensor<4x!tt.ptr<i32>>
    tt.return
  }

  tt.func public @tgt(%ptr: !tt.ptr<i32>, %val: tensor<4xi32>, %n: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %bp = tt.splat %ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    tt.store %ptrs, %val : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
