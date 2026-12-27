// Ported from Alive2: unit/fp/reduce_fmaximum/single-lane.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @t0(%x: tensor<1xf32>) -> f32 {
    %r = tt.unsplat %x : tensor<1xf32>
    tt.return %r : f32
  }

  tt.func @t1(%x: tensor<1xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.maximumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<1xf32>) -> f32
    tt.return %r : f32
  }
}
