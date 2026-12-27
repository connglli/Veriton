// Ported from Alive2: alive-tv/fp/fptrunc-fmf-fail.srctgt.ll
// ERROR: Target is more poisonous than source
// A finite f32 (e.g., 100000.0) overflows f16 to +inf, making tgt poison due to fastmath<ninf>.
module {
  tt.func public @src(%a: f32) -> f16 {
    %b = arith.negf %a fastmath<ninf> : f32
    %c = arith.truncf %b : f32 to f16
    tt.return %c : f16
  }
  tt.func public @tgt(%a: f32) -> f16 {
    %b = arith.truncf %a fastmath<ninf> : f32 to f16
    %c = arith.negf %b fastmath<ninf> : f16
    tt.return %c : f16
  }
}
