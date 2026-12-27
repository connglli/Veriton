// Ported from Alive2: alive-tv/uscmp.srctgt.ll
module {
  tt.func public @f1(%x: i32, %y: i32) -> i8 {
    %lt = arith.cmpi ult, %x, %y : i32
    %gt = arith.cmpi ugt, %x, %y : i32
    %cm1 = arith.constant -1 : i8
    %c0_8 = arith.constant 0 : i8
    %c1_8 = arith.constant 1 : i8
    %s1 = arith.select %gt, %c1_8, %c0_8 : i8
    %r = arith.select %lt, %cm1, %s1 : i8
    tt.return %r : i8
  }
  tt.func public @f2(%x: tensor<2xi32>, %y: tensor<2xi32>) -> tensor<2xi8> {
    %lt = arith.cmpi ult, %x, %y : tensor<2xi32>
    %gt = arith.cmpi ugt, %x, %y : tensor<2xi32>
    %cm1 = arith.constant dense<-1> : tensor<2xi8>
    %c0_8 = arith.constant dense<0> : tensor<2xi8>
    %c1_8 = arith.constant dense<1> : tensor<2xi8>
    %s1 = arith.select %gt, %c1_8, %c0_8 : tensor<2xi1>, tensor<2xi8>
    %r = arith.select %lt, %cm1, %s1 : tensor<2xi1>, tensor<2xi8>
    tt.return %r : tensor<2xi8>
  }
}
