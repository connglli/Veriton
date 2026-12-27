// Paired target for extractelement1.src.mlir
module {
  tt.func @const_fold_0() -> i4 {
    %r = arith.constant 3 : i4
    tt.return %r : i4
  }

  tt.func @const_fold_poison_lane() -> i4 {
    %r = arith.constant 5 : i4
    tt.return %r : i4
  }

  tt.func @const_fold_oob_idx() -> i4 {
    %r = ub.poison : i4
    tt.return %r : i4
  }

  tt.func @const_fold_poison_idx() -> i4 {
    %r = ub.poison : i4
    tt.return %r : i4
  }
}
