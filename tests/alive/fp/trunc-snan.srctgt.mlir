// Ported from Alive2: alive-tv/fp/trunc-snan.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src() -> i1 {
    %c = arith.constant 0x7FF0100000000000 : f64
    %f = arith.truncf %c : f64 to f32
    %d = arith.extf %f : f32 to f64
    %isnan = arith.cmpf uno, %d, %d : f64
    tt.return %isnan : i1
  }
  tt.func public @tgt() -> i1 {
    %f = arith.constant false
    tt.return %f : i1
  }
}
