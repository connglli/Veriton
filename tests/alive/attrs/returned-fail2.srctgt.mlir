// Ported from Alive2: alive-tv/attrs/returned-fail2.srctgt.ll
// ERROR: Target is more poisonous than source
// Adding `returned %0` when returning zeroinitializer poisons lanes where %0 != 0.
module {
  tt.func public @src(%x: tensor<2xi4>) -> tensor<2xi4> {
    tt.return %x : tensor<2xi4>
  }
  tt.func public @tgt(%x: tensor<2xi4>) -> tensor<2xi4> {
    %z = arith.constant dense<0> : tensor<2xi4>
    %eq = arith.cmpi eq, %x, %z : tensor<2xi4>
    %p = ub.poison : tensor<2xi4>
    %r = arith.select %eq, %z, %p : tensor<2xi1>, tensor<2xi4>
    tt.return %r : tensor<2xi4>
  }
}
