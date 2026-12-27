// Ported from Alive2: alive-tv/reduce_smin.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: tensor<2xi8>) -> i8 {
    %c0 = arith.constant dense<0> : tensor<1xi32>
    %c1 = arith.constant dense<1> : tensor<1xi32>
    %g0 = tt.gather %x[%c0] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %g1 = tt.gather %x[%c1] {axis = 0 : i32} : (tensor<2xi8>, tensor<1xi32>) -> tensor<1xi8>
    %v0 = tt.unsplat %g0 : tensor<1xi8>
    %v1 = tt.unsplat %g1 : tensor<1xi8>
    %cmp = arith.cmpi slt, %v0, %v1 : i8
    %r = arith.select %cmp, %v0, %v1 : i8
    tt.return %r : i8
  }
  tt.func public @tgt(%x: tensor<2xi8>) -> i8 {
    %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %m = arith.minsi %a, %b : i8
      tt.reduce.return %m : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }
}
