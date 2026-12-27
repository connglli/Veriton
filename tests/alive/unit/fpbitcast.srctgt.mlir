// Ported from Alive2: unit/fpbitcast.opt
module {
  tt.func @src(%a: f16) -> i16 {
    %z = arith.constant 0.0 : f16
    %v = arith.divf %a, %z : f16
    %r = arith.bitcast %v : f16 to i16
    tt.return %r : i16
  }
  tt.func @tgt(%a: f16) -> i16 {
    %z = arith.constant 0.0 : f16
    %v = arith.divf %a, %z : f16
    %r = arith.bitcast %v : f16 to i16
    tt.return %r : i16
  }
}
