// Ported from Alive2: unit/fpbitcast2.opt
// ERROR: Value mismatch
module {
  tt.func @src() -> i32 {
    %z = arith.constant 0.0 : f32
    %v = arith.divf %z, %z : f32
    %r = arith.bitcast %v : f32 to i32
    tt.return %r : i32
  }
  tt.func @tgt() -> i32 {
    %r = arith.constant 2139095040 : i32
    tt.return %r : i32
  }
}
