// Paired target for folds.src.mlir
module {
  tt.func @idempotent(%a: i8) -> i8 {
    %r = math.absi %a : i8
    tt.return %r : i8
  }

  tt.func @poison() -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }
}
