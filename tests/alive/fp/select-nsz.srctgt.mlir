// Ported from Alive2: alive-tv/fp/select-nsz.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%x: f32, %y: f32, %b: i1) -> f32 {
    %ny = arith.negf %y : f32
    %s = arith.select %b, %x, %ny : f32
    %r = arith.negf %s fastmath<nsz> : f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32, %y: f32, %b: i1) -> f32 {
    %xneg = arith.negf %x fastmath<nsz> : f32
    %a = arith.select %b, %xneg, %y : f32
    tt.return %a : f32
  }
}
