// Ported from Alive2: alive-tv/fp/fpext-trunc.srctgt.ll
module {
  tt.func public @f0(%a: f16) -> f16 {
    tt.return %a : f16
  }
  tt.func public @f1(%a: f32) -> f16 {
    %b = arith.truncf %a fastmath<nnan> : f32 to f16
    %c = arith.negf %b fastmath<nnan> : f16
    tt.return %c : f16
  }
  tt.func public @f2(%a: f16) -> f16 {
    %b = arith.addf %a, %a fastmath<nnan> : f16
    tt.return %b : f16
  }
}
