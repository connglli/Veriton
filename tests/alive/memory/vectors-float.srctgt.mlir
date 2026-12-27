// Ported from Alive2: alive-tv/memory/vectors-float.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<f32>) -> i64 {
    %rng = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %sp = tt.splat %p : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %ptrs = tt.addptr %sp, %rng : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    %vals = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
    tt.store %ptrs, %vals : tensor<2x!tt.ptr<f32>>
    %p64 = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i64>
    %i = tt.load %p64 : !tt.ptr<i64>
    tt.return %i : i64
  }
  tt.func public @tgt(%p: !tt.ptr<f32>) -> i64 {
    %rng = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %sp = tt.splat %p : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
    %ptrs = tt.addptr %sp, %rng : tensor<2x!tt.ptr<f32>>, tensor<2xi32>
    %vals = arith.constant dense<[1.0, 2.0]> : tensor<2xf32>
    tt.store %ptrs, %vals : tensor<2x!tt.ptr<f32>>
    %c = arith.constant 4611686019492741120 : i64
    tt.return %c : i64
  }
}
