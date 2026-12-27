// Ported from Alive2: unit/fp-casts.opt
module {
  tt.func @sitofp() -> f32 {
    %c = arith.constant -1 : i32
    %r = arith.sitofp %c : i32 to f32
    tt.return %r : f32
  }

  tt.func @uitofp() -> f32 {
    %c = arith.constant -1 : i8
    %r = arith.uitofp %c : i8 to f32
    tt.return %r : f32
  }

  tt.func @fp2si() -> i32 {
    %c = arith.constant -1.0 : f32
    %r = arith.fptosi %c : f32 to i32
    tt.return %r : i32
  }

  tt.func @fp2si_oob() -> i2 {
    %c = arith.constant -200.0 : f32
    %r = arith.fptosi %c : f32 to i2
    tt.return %r : i2
  }

  tt.func @fp2ui() -> i8 {
    %c = arith.constant 255.0 : f32
    %r = arith.fptoui %c : f32 to i8
    tt.return %r : i8
  }

  tt.func @fp2ui_neg_oob() -> i8 {
    %c = arith.constant -1.0 : f32
    %r = arith.fptoui %c : f32 to i8
    tt.return %r : i8
  }
}
