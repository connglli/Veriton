// Ported from Alive2: alive-tv/umul_overflow-vector.srctgt.ll
module {
  tt.func public @src(%x: tensor<2xi4>, %y: tensor<2xi4>) -> tensor<2xi1> {
    %p1 = ub.poison : tensor<1xi4>
    %m1 = arith.constant dense<-1> : tensor<1xi4>
    %j = tt.join %p1, %m1 : tensor<1xi4> -> tensor<1x2xi4>
    %num = tt.reshape %j : tensor<1x2xi4> -> tensor<2xi4>
    %t0 = arith.divui %num, %x : tensor<2xi4>
    %r = arith.cmpi uge, %t0, %y : tensor<2xi4>
    tt.return %r : tensor<2xi1>
  }
  tt.func public @tgt(%x: tensor<2xi4>, %y: tensor<2xi4>) -> tensor<2xi1> {
    %xe = arith.extui %x : tensor<2xi4> to tensor<2xi8>
    %ye = arith.extui %y : tensor<2xi4> to tensor<2xi8>
    %prod = arith.muli %xe, %ye : tensor<2xi8>
    %c15 = arith.constant dense<15> : tensor<2xi8>
    %not_ov = arith.cmpi ule, %prod, %c15 : tensor<2xi8>
    tt.return %not_ov : tensor<2xi1>
  }
}
