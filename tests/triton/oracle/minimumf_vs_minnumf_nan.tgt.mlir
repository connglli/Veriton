// Buggy target: minnumf ignores NaN instead of propagating it.
module {
  tt.func public @k_minf(%A: !tt.ptr<f32>, %B: !tt.ptr<f32>, %O: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ab = tt.splat %A : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %ap = tt.addptr %ab, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %a = tt.load %ap : tensor<4x!tt.ptr<f32>>
    %bb = tt.splat %B : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %bp = tt.addptr %bb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %b = tt.load %bp : tensor<4x!tt.ptr<f32>>
    %r = arith.minnumf %a, %b : tensor<4xf32>
    %ob = tt.splat %O : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
