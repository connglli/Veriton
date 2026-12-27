// Sound: single unconstrained !tt.ptr<f32> with strided addptr accesses shares a
// uniform byte residue mod 4, enabling 4-byte slot granularity soundly.
module {
  tt.func public @src(%p: !tt.ptr<f32>, %v: tensor<8xf32>) -> tensor<8xf32> {
    %rng = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %sp = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptrs = tt.addptr %sp, %rng : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %ptrs, %v : tensor<8x!tt.ptr<f32>>
    %r = tt.load %ptrs : tensor<8x!tt.ptr<f32>>
    tt.return %r : tensor<8xf32>
  }
  tt.func public @tgt(%p: !tt.ptr<f32>, %v: tensor<8xf32>) -> tensor<8xf32> {
    %rng = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %sp = tt.splat %p : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %ptrs = tt.addptr %sp, %rng : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %ptrs, %v : tensor<8x!tt.ptr<f32>>
    tt.return %v : tensor<8xf32>
  }
}
