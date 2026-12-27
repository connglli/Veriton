// Ported from Alive2: unit/fp/reduce_fmaxmin.opt
module {
  tt.func @max_const() -> f32 {
    %v0 = arith.constant 1.0 : f32
    %v1 = arith.constant 3.0 : f32
    %s0 = tt.splat %v0 : f32 -> tensor<1xf32>
    %s1 = tt.splat %v1 : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maxnumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }

  tt.func @min_const() -> f32 {
    %v0 = arith.constant 1.0 : f32
    %v1 = arith.constant 3.0 : f32
    %s0 = tt.splat %v0 : f32 -> tensor<1xf32>
    %s1 = tt.splat %v1 : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.minnumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }

  tt.func @max_lane0_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %s0 = tt.splat %nan : f32 -> tensor<1xf32>
    %s1 = tt.splat %c3 : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maxnumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }

  tt.func @max_lane1_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %s0 = tt.splat %c3 : f32 -> tensor<1xf32>
    %s1 = tt.splat %nan : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maxnumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }

  tt.func @min_lane0_nan() -> f32 {
    %z = arith.constant 0.0 : f32
    %nan = arith.divf %z, %z : f32
    %c3 = arith.constant 3.0 : f32
    %s0 = tt.splat %nan : f32 -> tensor<1xf32>
    %s1 = tt.splat %c3 : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.minnumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }
}
