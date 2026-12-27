// Ported from Alive2: unit/fp/reduce_fminimum/poison-0.opt
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%x: tensor<2xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.minimumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<2xf32>) -> f32
    tt.return %r : f32
  }
  tt.func @tgt(%x: tensor<2xf32>) -> f32 {
    %r = ub.poison : f32
    tt.return %r : f32
  }
}
