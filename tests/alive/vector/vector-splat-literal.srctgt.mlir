// Ported from Alive2: alive-tv/vector/vector-splat-literal.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: tensor<2xi8>) -> tensor<2xi8> {
    %s2 = arith.constant 2 : i8
    %c2 = tt.splat %s2 : i8 -> tensor<2xi8>
    %s0 = arith.constant 0 : i8
    %c0 = tt.splat %s0 : i8 -> tensor<2xi8>
    %rem = arith.remsi %x, %c2 : tensor<2xi8>
    %cmp = arith.cmpi slt, %rem, %c0 : tensor<2xi8>
    %add = arith.select %cmp, %c2, %c0 : tensor<2xi1>, tensor<2xi8>
    tt.return %add : tensor<2xi8>
  }
  tt.func public @tgt(%x: tensor<2xi8>) -> tensor<2xi8> {
    %s2 = arith.constant 2 : i8
    %c2 = tt.splat %s2 : i8 -> tensor<2xi8>
    %rem = arith.remsi %x, %c2 : tensor<2xi8>
    %tmp1 = arith.andi %rem, %c2 : tensor<2xi8>
    tt.return %tmp1 : tensor<2xi8>
  }
}
