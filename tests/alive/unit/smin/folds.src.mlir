// Ported from Alive2: unit/smin/folds.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @absorb(%a: i8) -> i8 {
    %c = arith.constant -128 : i8
    %r = arith.minsi %c, %a : i8
    tt.return %r : i8
  }

  tt.func @identity(%a: i8) -> i8 {
    %c = arith.constant 127 : i8
    %r = arith.minsi %c, %a : i8
    tt.return %r : i8
  }

  tt.func @idempotent(%a: i8) -> i8 {
    %r = arith.minsi %a, %a : i8
    tt.return %r : i8
  }

  tt.func @poison_lhs(%a: i8) -> i8 {
    %p = ub.poison : i8
    %r = arith.minsi %p, %a : i8
    tt.return %r : i8
  }

  tt.func @poison_rhs(%a: i8) -> i8 {
    %p = ub.poison : i8
    %r = arith.minsi %a, %p : i8
    tt.return %r : i8
  }
}
