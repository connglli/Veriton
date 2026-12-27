// Ported from Alive2: unit/smax/folds.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @absorb(%a: i8) -> i8 {
    %c = arith.constant 127 : i8
    %r = arith.maxsi %c, %a : i8
    tt.return %r : i8
  }

  tt.func @identity(%a: i8) -> i8 {
    %c = arith.constant -128 : i8
    %r = arith.maxsi %c, %a : i8
    tt.return %r : i8
  }

  tt.func @idempotent(%a: i8) -> i8 {
    %r = arith.maxsi %a, %a : i8
    tt.return %r : i8
  }

  tt.func @poison_lhs(%a: i8) -> i8 {
    %p = ub.poison : i8
    %r = arith.maxsi %p, %a : i8
    tt.return %r : i8
  }

  tt.func @poison_rhs(%a: i8) -> i8 {
    %p = ub.poison : i8
    %r = arith.maxsi %a, %p : i8
    tt.return %r : i8
  }
}
