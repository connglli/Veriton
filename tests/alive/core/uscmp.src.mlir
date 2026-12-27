// Ported from Alive2: alive-tv/uscmp.srctgt.ll
module {
  tt.func public @f1(%x: i32, %y: i32) -> i8 {
    %c0 = arith.constant 0 : i32
    %c10 = arith.constant 10 : i32
    %xge = arith.cmpi sge, %x, %c0 : i32
    %xlt = arith.cmpi slt, %x, %c10 : i32
    %yge = arith.cmpi sge, %y, %c0 : i32
    %ylt = arith.cmpi slt, %y, %c10 : i32
    %a1 = arith.andi %xge, %xlt : i1
    %a2 = arith.andi %yge, %ylt : i1
    %ok = arith.andi %a1, %a2 : i1
    llvm.intr.assume %ok : i1
    %lt = arith.cmpi slt, %x, %y : i32
    %gt = arith.cmpi sgt, %x, %y : i32
    %cm1 = arith.constant -1 : i8
    %c0_8 = arith.constant 0 : i8
    %c1_8 = arith.constant 1 : i8
    %s1 = arith.select %gt, %c1_8, %c0_8 : i8
    %r = arith.select %lt, %cm1, %s1 : i8
    tt.return %r : i8
  }
  tt.func public @f2(%x: tensor<2xi32>, %y: tensor<2xi32>) -> tensor<2xi8> {
    %c0 = arith.constant dense<0> : tensor<2xi32>
    %c10 = arith.constant dense<10> : tensor<2xi32>
    %xge = arith.cmpi sge, %x, %c0 : tensor<2xi32>
    %xlt = arith.cmpi slt, %x, %c10 : tensor<2xi32>
    %yge = arith.cmpi sge, %y, %c0 : tensor<2xi32>
    %ylt = arith.cmpi slt, %y, %c10 : tensor<2xi32>
    %a1 = arith.andi %xge, %xlt : tensor<2xi1>
    %a2 = arith.andi %yge, %ylt : tensor<2xi1>
    %okv = arith.andi %a1, %a2 : tensor<2xi1>
    %ok = "tt.reduce"(%okv) <{axis = 0 : i32}> ({
    ^bb0(%p: i1, %q: i1):
      %m = arith.andi %p, %q : i1
      tt.reduce.return %m : i1
    }) : (tensor<2xi1>) -> i1
    llvm.intr.assume %ok : i1
    %lt = arith.cmpi slt, %x, %y : tensor<2xi32>
    %gt = arith.cmpi sgt, %x, %y : tensor<2xi32>
    %cm1 = arith.constant dense<-1> : tensor<2xi8>
    %c0_8 = arith.constant dense<0> : tensor<2xi8>
    %c1_8 = arith.constant dense<1> : tensor<2xi8>
    %s1 = arith.select %gt, %c1_8, %c0_8 : tensor<2xi1>, tensor<2xi8>
    %r = arith.select %lt, %cm1, %s1 : tensor<2xi1>, tensor<2xi8>
    tt.return %r : tensor<2xi8>
  }
}
