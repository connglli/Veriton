// Ported from Alive2: unit/reduce_umax/commutative.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @c0(%x: tensor<2xi8>) -> i8 {
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %r = arith.maxui %v0, %v1 : i8
    tt.return %r : i8
  }

  tt.func @e0(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.maxui %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }

  tt.func @c1(%x: tensor<2xi8>) -> i8 {
    %c1_i = arith.constant dense<1> : tensor<1xi32>
    %c0_i = arith.constant dense<0> : tensor<1xi32>
    %g0 = tt.gather %x[%c1_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c0_i] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %r = arith.maxui %v0, %v1 : i8
    tt.return %r : i8
  }

  tt.func @e1(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.maxui %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }
}
