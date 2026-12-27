// Ported from Alive2: unit/vector/extractelement1.opt
module {
  tt.func @const_fold_0() -> i4 {
    %c3 = arith.constant 3 : i4
    %p = ub.poison : i4
    %s0 = tt.splat %c3 : i4 -> tensor<1xi4>
    %s1 = tt.splat %p : i4 -> tensor<1xi4>
    %j = tt.join %s0, %s1 : tensor<1xi4> -> tensor<1x2xi4>
    %v = tt.reshape %j : tensor<1x2xi4> -> tensor<2xi4>
    %idx = arith.constant dense<0> : tensor<1xi32>
    %g = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<2xi4>, tensor<1xi32>) -> tensor<1xi4>
    %r = tt.unsplat %g : tensor<1xi4>
    tt.return %r : i4
  }

  tt.func @const_fold_poison_lane() -> i4 {
    %c3 = arith.constant 3 : i4
    %p = ub.poison : i4
    %s0 = tt.splat %c3 : i4 -> tensor<1xi4>
    %s1 = tt.splat %p : i4 -> tensor<1xi4>
    %j = tt.join %s0, %s1 : tensor<1xi4> -> tensor<1x2xi4>
    %v = tt.reshape %j : tensor<1x2xi4> -> tensor<2xi4>
    %idx = arith.constant dense<1> : tensor<1xi32>
    %g = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<2xi4>, tensor<1xi32>) -> tensor<1xi4>
    %r = tt.unsplat %g : tensor<1xi4>
    tt.return %r : i4
  }

  tt.func @const_fold_oob_idx() -> i4 {
    %v = arith.constant dense<[3, 4]> : tensor<2xi4>
    %idx = arith.constant dense<3> : tensor<1xi32>
    %g = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<2xi4>, tensor<1xi32>) -> tensor<1xi4>
    %r = tt.unsplat %g : tensor<1xi4>
    tt.return %r : i4
  }

  tt.func @const_fold_poison_idx() -> i4 {
    %v = arith.constant dense<[3, 4]> : tensor<2xi4>
    %idx = ub.poison : tensor<1xi32>
    %g = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<2xi4>, tensor<1xi32>) -> tensor<1xi4>
    %r = tt.unsplat %g : tensor<1xi4>
    tt.return %r : i4
  }
}
