// Buggy target: uses arith.maxnumf (PropagateNan.NONE) instead of arith.maximumf.
module {
  tt.func public @k_max_nan_all(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) {
    %c4 = arith.constant dense<4> : tensor<4x1xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %re0 = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %row = arith.muli %re0, %c4 : tensor<4x1xi32>
    %re1 = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %rb0 = tt.broadcast %row : tensor<4x1xi32> -> tensor<4x4xi32>
    %rb1 = tt.broadcast %re1 : tensor<1x4xi32> -> tensor<4x4xi32>
    %offs = arith.addi %rb0, %rb1 : tensor<4x4xi32>
    %ib = tt.splat %in_ptr : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %ip = tt.addptr %ib, %offs : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %a = tt.load %ip : tensor<4x4x!tt.ptr<f32>>
    %m = "tt.reduce"(%a) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %mx = arith.maxnumf %x, %y : f32
      tt.reduce.return %mx : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    %ob = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %op = tt.addptr %ob, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %op, %m : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
