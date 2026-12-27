// Ported from Alive2: alive-tv/vector/rem.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: tensor<2xi8>) -> tensor<2xi8> {
    %c2 = arith.constant dense<2> : tensor<2xi8>
    %c0 = arith.constant dense<0> : tensor<2xi8>
    %rem = arith.remsi %x, %c2 : tensor<2xi8>
    %cmp = arith.cmpi slt, %rem, %c0 : tensor<2xi8>
    %add = arith.select %cmp, %c2, %c0 : tensor<2xi1>, tensor<2xi8>
    tt.return %add : tensor<2xi8>
  }
  tt.func public @tgt(%x: tensor<2xi8>) -> tensor<2xi8> {
    %c2 = arith.constant dense<2> : tensor<2xi8>
    %rem = arith.remsi %x, %c2 : tensor<2xi8>
    %tmp1 = arith.andi %rem, %c2 : tensor<2xi8>
    tt.return %tmp1 : tensor<2xi8>
  }
}
