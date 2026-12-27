// Ported from Alive2: alive-tv/memory/vectors-small-fail.srctgt.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%p: !tt.ptr<i1>) {
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sp = tt.splat %p : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %ptrs = tt.addptr %sp, %rng : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
    %v = arith.constant dense<[true, false, true, true]> : tensor<4xi1>
    tt.store %ptrs, %v : tensor<4x!tt.ptr<i1>>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i1>) {
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %sp = tt.splat %p : !tt.ptr<i1> -> tensor<4x!tt.ptr<i1>>
    %ptrs = tt.addptr %sp, %rng : tensor<4x!tt.ptr<i1>>, tensor<4xi32>
    %v = arith.constant dense<[true, false, false, true]> : tensor<4xi1>
    tt.store %ptrs, %v : tensor<4x!tt.ptr<i1>>
    tt.return
  }
}
