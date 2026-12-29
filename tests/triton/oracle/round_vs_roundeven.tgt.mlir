// Buggy target: math.ceil instead of math.floor diverges on fractional values.
module {
  tt.func public @k_floor(%X: !tt.ptr<f32>, %O: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %r = math.ceil %x : tensor<4xf32>
    %ob = tt.splat %O : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
