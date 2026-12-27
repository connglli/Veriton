// Ported from Alive2: unit/reduce_mul/expand-poison-2.opt
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
module {
  tt.func @src(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.muli %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }
  tt.func @tgt(%x: tensor<2xi8>) -> i8 {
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
