// Ported from Alive2: unit/abs/folds.opt & undef-poison-folds.opt
// TEST-ARGS: --allow-poison-input
module {
  tt.func @idempotent(%a: i8) -> i8 {
    %t0 = math.absi %a : i8
    %r = math.absi %t0 : i8
    tt.return %r : i8
  }

  tt.func @poison() -> i8 {
    %p = ub.poison : i8
    %r = math.absi %p : i8
    tt.return %r : i8
  }
}
