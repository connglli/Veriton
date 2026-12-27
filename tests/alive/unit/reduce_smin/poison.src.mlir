// Ported from Alive2: unit/reduce_smin/poison-1.opt & poison-2.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @poison_all() -> i8 {
    %p = ub.poison : tensor<2xi8>
    %r = "tt.reduce"(%p) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.minsi %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }

  tt.func @poison_lane1(%v0: i8) -> i8 {
    %p = ub.poison : i8
    %s0 = tt.splat %v0 : i8 -> tensor<1xi8>
    %s1 = tt.splat %p : i8 -> tensor<1xi8>
    %j = tt.join %s0, %s1 : tensor<1xi8> -> tensor<1x2xi8>
    %vec = tt.reshape %j : tensor<1x2xi8> -> tensor<2xi8>
    %r = "tt.reduce"(%vec) <{axis = 0 : i32}> ({
    ^bb0(%a: i8, %b: i8):
      %c = arith.minsi %a, %b : i8
      tt.reduce.return %c : i8
    }) : (tensor<2xi8>) -> i8
    tt.return %r : i8
  }
}
