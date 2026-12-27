// Paired target for poison.src.mlir
module {
  tt.func @poison_all() -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }

  tt.func @poison_lane1(%v0: i8) -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }
}
