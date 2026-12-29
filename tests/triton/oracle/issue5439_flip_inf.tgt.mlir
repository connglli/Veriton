// Buggy pre-#5439 target: arithmetic sum-subtract flip corrupts +inf into NaN.
module {
  tt.func public @k_flip_inf(%out_ptr: !tt.ptr<f32>, %x_ptr: !tt.ptr<f32>) {
    %offs = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %xbp = tt.splat %x_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %xptrs = tt.addptr %xbp, %offs : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %x = tt.load %xptrs : tensor<8x!tt.ptr<f32>>
    %y = tt.reshape %x : tensor<8xf32> -> tensor<4x2xf32>
    %sr = "tt.reduce"(%y) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.addf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<4x2xf32>) -> tensor<4xf32>
    %se = tt.expand_dims %sr {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %sb = tt.broadcast %se : tensor<4x1xf32> -> tensor<4x2xf32>
    %yf = arith.subf %sb, %y : tensor<4x2xf32>
    %out = tt.reshape %yf : tensor<4x2xf32> -> tensor<8xf32>
    %obp = tt.splat %out_ptr : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %optrs = tt.addptr %obp, %offs : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %optrs, %out : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
