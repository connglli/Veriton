// Paired target for fp-casts.src.mlir
module {
  tt.func @sitofp() -> f32 {
    %r = arith.constant -1.0 : f32
    tt.return %r : f32
  }

  tt.func @uitofp() -> f32 {
    %r = arith.constant 255.0 : f32
    tt.return %r : f32
  }

  tt.func @fp2si() -> i32 {
    %r = arith.constant -1 : i32
    tt.return %r : i32
  }

  tt.func @fp2si_oob() -> i2 {
    %r = ub.poison : i2
    tt.return %r : i2
  }

  tt.func @fp2ui() -> i8 {
    %r = arith.constant -1 : i8
    tt.return %r : i8
  }

  tt.func @fp2ui_neg_oob() -> i8 {
    %r = ub.poison : i8
    tt.return %r : i8
  }
}
