// Ported from Alive2: alive-tv/fp/fptosi-nsz.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src() -> i8 {
    %c = arith.constant -0.000000e+00 : f32
    %i = arith.fptosi %c : f32 to i8
    tt.return %i : i8
  }
  tt.func public @tgt() -> i8 {
    %p = ub.poison : i8
    tt.return %p : i8
  }
}
