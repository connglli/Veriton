// Buggy target: lowers copysign(x, y) to select(y < 0.0, -abs(x), abs(x)), breaking y = -0.0.
module {
  tt.func public @k_copysign(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %O: !tt.ptr<f32>) {
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %z = arith.constant dense<0.0> : tensor<4xf32>
    %xb = tt.splat %X : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %x = tt.load %xp : tensor<4x!tt.ptr<f32>>
    %yb = tt.splat %Y : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %yp = tt.addptr %yb, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %y = tt.load %yp : tensor<4x!tt.ptr<f32>>
    %ax = math.absf %x : tensor<4xf32>
    %nax = arith.negf %ax : tensor<4xf32>
    %lt = arith.cmpf olt, %y, %z : tensor<4xf32>
    %r = arith.select %lt, %nax, %ax : tensor<4xi1>, tensor<4xf32>
    %ob = tt.splat %O : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %off : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %r : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
