// Ported from Alive2: alive-tv/vector/vector-splice-lane-poison.srctgt.ll
// TEST-ARGS: --allow-poison-input
// Only the lanes that come from the poison operand are poison.
module {
  tt.func public @src(%a: tensor<4xi32>) -> i32 {
    %p = ub.poison : tensor<4xi32>
    %j = tt.join %a, %p : tensor<4xi32> -> tensor<4x2xi32>
    %t = tt.trans %j {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    %ap = tt.reshape %t : tensor<2x4xi32> -> tensor<8xi32>
    %idx = arith.constant dense<[2, 3, 4, 5]> : tensor<4xi32>
    %r = tt.gather %ap[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    %i1 = arith.constant dense<[1]> : tensor<1xi32>
    %g = tt.gather %r[%i1] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %e = tt.unsplat %g : tensor<1xi32>
    tt.return %e : i32
  }
  tt.func public @tgt(%a: tensor<4xi32>) -> i32 {
    %i3 = arith.constant dense<[3]> : tensor<1xi32>
    %g = tt.gather %a[%i3] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %e = tt.unsplat %g : tensor<1xi32>
    tt.return %e : i32
  }
}
