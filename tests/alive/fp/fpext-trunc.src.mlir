// Ported from Alive2: alive-tv/fp/fpext-trunc.srctgt.ll
module {
  tt.func public @f0(%a: f16) -> f16 {
    %e = arith.extf %a : f16 to f32
    %t = arith.truncf %e : f32 to f16
    tt.return %t : f16
  }
  tt.func public @f1(%a: f32) -> f16 {
    %b = arith.negf %a fastmath<nnan> : f32
    %c = arith.truncf %b fastmath<nnan> : f32 to f16
    tt.return %c : f16
  }
  tt.func public @f2(%a: f16) -> f16 {
    %av = arith.extf %a fastmath<nnan> : f16 to f32
    %c = arith.addf %av, %av fastmath<nnan> : f32
    %d = arith.truncf %c fastmath<nnan> : f32 to f16
    tt.return %d : f16
  }
}
