// Ported from Alive2: unit/fp/reduce_fminimum/commutative.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @t0(%x: tensor<2xf32>) -> f32 {
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g1 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %v0 = tt.unsplat %g0 : tensor<1xf32>
    %v1 = tt.unsplat %g1 : tensor<1xf32>
    %r = arith.minimumf %v0, %v1 : f32
    tt.return %r : f32
  }

  tt.func @t1(%x: tensor<2xf32>) -> f32 {
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %g0 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %g1 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xf32>, tensor<1xi32>) -> tensor<1xf32>
    %v0 = tt.unsplat %g0 : tensor<1xf32>
    %v1 = tt.unsplat %g1 : tensor<1xf32>
    %r = arith.minimumf %v0, %v1 : f32
    tt.return %r : f32
  }

  tt.func @t2(%v0: f32, %v1: f32) -> f32 {
    %r = arith.minimumf %v0, %v1 : f32
    tt.return %r : f32
  }
}
