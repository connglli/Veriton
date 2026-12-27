// Cross-check tt.gather in-bounds defined execution and OOB poison return.
// TEST-ARGS: --check-poison
// CHECK: Status: UB-free
// CHECK: Return poison: reachable
module {
  tt.func public @gather_oob(%idx: tensor<2xi32>) -> tensor<2xi16> {
    %src = arith.constant dense<[10, 20, 30, 40]> : tensor<4xi16>
    %r = tt.gather %src[%idx] {axis = 0 : i32} : (tensor<4xi16>, tensor<2xi32>) -> tensor<2xi16>
    tt.return %r : tensor<2xi16>
  }
}
