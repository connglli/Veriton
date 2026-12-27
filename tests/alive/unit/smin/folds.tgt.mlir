// Paired target for folds.src.mlir
module {
  tt.func @absorb(%a: i8) -> i8 {
    %r = arith.constant -128 : i8
    tt.return %r : i8
  }

  tt.func @identity(%a: i8) -> i8 {
    tt.return %a : i8
  }

  tt.func @idempotent(%a: i8) -> i8 {
    tt.return %a : i8
  }

  tt.func @poison_lhs(%a: i8) -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }

  tt.func @poison_rhs(%a: i8) -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }
}
