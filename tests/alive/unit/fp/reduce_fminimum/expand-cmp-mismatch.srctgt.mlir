// Ported from Alive2: unit/fp/reduce_fminimum/expand-undef.opt
// ERROR: Value mismatch
module {
  tt.func @src(%v0: f32, %v1: f32) -> f32 {
    %s0 = tt.splat %v0 : f32 -> tensor<1xf32>
    %s1 = tt.splat %v1 : f32 -> tensor<1xf32>
    %j = tt.join %s0, %s1 : tensor<1xf32> -> tensor<1x2xf32>
    %vec = tt.reshape %j : tensor<1x2xf32> -> tensor<2xf32>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.minimumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }
  tt.func @tgt(%v0: f32, %v1: f32) -> f32 {
    %cmp = arith.cmpf olt, %v0, %v1 : f32
    %r = arith.select %cmp, %v0, %v1 : f32
    tt.return %r : f32
  }
}
