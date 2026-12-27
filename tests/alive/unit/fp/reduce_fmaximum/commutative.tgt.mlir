// Paired target for commutative.src.mlir
module {
  tt.func @t0(%x: tensor<2xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maximumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }

  tt.func @t1(%x: tensor<2xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maximumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }

  tt.func @t2(%v0: f32, %v1: f32) -> f32 {
    %s0 = tt.splat %v1 : f32 -> tensor<1xf32>
    %s1 = tt.splat %v0 : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maximumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }
}
