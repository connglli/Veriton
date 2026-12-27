// Ported from Alive2: unit/fp/reduce_fminimumnum.opt
module {
  tt.func @four_lanes_tree(%x: tensor<4xf32>) -> f32 {
    %i0 = arith.constant dense<0> : tensor<1xi32>
    %i1 = arith.constant dense<1> : tensor<1xi32>
    %i2 = arith.constant dense<2> : tensor<1xi32>
    %i3 = arith.constant dense<3> : tensor<1xi32>
    %g0 = tt.gather %x[%i0] {axis = 0 : i32} : (tensor<4xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g1 = tt.gather %x[%i1] {axis = 0 : i32} : (tensor<4xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g2 = tt.gather %x[%i2] {axis = 0 : i32} : (tensor<4xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g3 = tt.gather %x[%i3] {axis = 0 : i32} : (tensor<4xf32>, tensor<1xi32>) -> tensor<1xf32>
    %v0 = tt.unsplat %g0 : tensor<1xf32>
    %v1 = tt.unsplat %g1 : tensor<1xf32>
    %v2 = tt.unsplat %g2 : tensor<1xf32>
    %v3 = tt.unsplat %g3 : tensor<1xf32>
    %a = arith.minnumf %v3, %v1 : f32
    %b = arith.minnumf %v2, %v0 : f32
    %r = arith.minnumf %a, %b : f32
    tt.return %r : f32
  }
}
