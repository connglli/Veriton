// Ported from Alive2: alive-tv/fp/phi-nsz.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: f32, %b: f32, %c: f32) -> f32 {
    %c0 = arith.constant 0.000000e+00 : f32
    %t1 = arith.cmpf oeq, %b, %c0 : f32
    cf.cond_br %t1, ^bb1, ^bb3(%a : f32)
  ^bb1:
    %t2 = arith.cmpf ogt, %c, %c : f32
    cf.cond_br %t2, ^bb2, ^bb3(%b : f32)
  ^bb2:
    cf.br ^bb3(%c : f32)
  ^bb3(%t4: f32):
    tt.return %t4 : f32
  }
  tt.func public @tgt(%a: f32, %b: f32, %c: f32) -> f32 {
    %c0 = arith.constant 0.000000e+00 : f32
    %t1 = arith.cmpf oeq, %b, %c0 : f32
    %t4 = arith.select %t1, %b, %a : f32
    tt.return %t4 : f32
  }
}
