// Unsound: addf(%x, -0.0) canonicalizes NaN payloads, so bitcast(addf(%x, -0.0)) != bitcast(%x).
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: f32) -> i32 {
    %nz = arith.constant -0.0 : f32
    %a = arith.addf %x, %nz : f32
    %b = arith.bitcast %a : f32 to i32
    tt.return %b : i32
  }
  tt.func public @tgt(%x: f32) -> i32 {
    %b = arith.bitcast %x : f32 to i32
    tt.return %b : i32
  }
}
