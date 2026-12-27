// Unsound: adding nnan on math.sqrt / arith.cmpf / math.floor / math.fma introduces poison on NaN
// and must be caught identically by veriton-tv and veriton-eval.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f16) -> f16 {
    %s = math.sqrt %x : f16
    %f = math.floor %s : f16
    tt.return %f : f16
  }
  tt.func public @tgt(%x: f16) -> f16 {
    %s = math.sqrt %x fastmath<nnan> : f16
    %f = math.floor %s fastmath<nnan> : f16
    tt.return %f : f16
  }
}
