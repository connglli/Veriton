// Ported from Alive2: unit/fabs/counterex.opt
// ERROR: Value mismatch
module {
  tt.func @src() -> f32 {
    %c = arith.constant 1.0 : f32
    %b = math.absf %c : f32
    tt.return %b : f32
  }
  tt.func @tgt() -> f32 {
    %b = arith.constant -1.0 : f32
    tt.return %b : f32
  }
}
