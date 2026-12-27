// Ported from Alive2: unit/reduce_mul/collapse.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @t0(%x: tensor<2xi8>) -> i8 {
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %r = arith.muli %v0, %v1 : i8
    tt.return %r : i8
  }

  tt.func @t1(%v0: i8, %v1: i8) -> i8 {
    %r = arith.muli %v0, %v1 : i8
    tt.return %r : i8
  }

  tt.func @t2(%x: tensor<2xi8>) -> i8 {
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %r = arith.muli %v0, %v1 overflow<nuw> : i8
    tt.return %r : i8
  }

  tt.func @t3(%x: tensor<2xi8>) -> i8 {
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %r = arith.muli %v0, %v1 overflow<nsw> : i8
    tt.return %r : i8
  }

  tt.func @t4(%x: tensor<2xi8>) -> i8 {
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %r = arith.muli %v0, %v1 overflow<nsw, nuw> : i8
    tt.return %r : i8
  }
}
