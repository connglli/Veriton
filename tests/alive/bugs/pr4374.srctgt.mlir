// Ported from Alive2: alive-tv/bugs/pr4374.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%a: f32, %b: f32) -> f32 {
    %nz = arith.constant -0.0 : f32
    %tmp3 = arith.subf %a, %b : f32
    %tmp4 = arith.subf %nz, %tmp3 : f32
    tt.return %tmp4 : f32
  }
  tt.func public @tgt(%a: f32, %b: f32) -> f32 {
    %tmp3 = arith.subf %b, %a : f32
    tt.return %tmp3 : f32
  }
}
