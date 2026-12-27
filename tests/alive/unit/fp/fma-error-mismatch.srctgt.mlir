// Ported from Alive2: unit/fp/fma-error-mismatch.opt
// ERROR: Value mismatch
module {
  tt.func @src() -> f32 {
    %c2 = arith.constant 2.0 : f32
    %c4 = arith.constant 4.0 : f32
    %c1 = arith.constant 1.0 : f32
    %t = math.fma %c2, %c4, %c1 : f32
    tt.return %t : f32
  }
  tt.func @tgt() -> f32 {
    %t = arith.constant 8.0 : f32
    tt.return %t : f32
  }
}
