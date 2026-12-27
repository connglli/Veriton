// Paired target for reduce_fminimumnum.src.mlir
module {
  tt.func @four_lanes_tree(%x: tensor<4xf32>) -> f32 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %c = arith.minnumf %a, %b : f32
      tt.reduce.return %c : f32
    }) : (tensor<4xf32>) -> f32
    tt.return %r : f32
  }
}
