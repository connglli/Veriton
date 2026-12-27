// Sound: canonical arithmetic NaN bit-patterns keep bitcast(addf(x, y)) == bitcast(addf(y, x)).
module {
  tt.func public @src(%x: f32, %y: f32) -> i32 {
    %a = arith.addf %x, %y : f32
    %b = arith.bitcast %a : f32 to i32
    tt.return %b : i32
  }
  tt.func public @tgt(%x: f32, %y: f32) -> i32 {
    %a = arith.addf %y, %x : f32
    %b = arith.bitcast %a : f32 to i32
    tt.return %b : i32
  }
}
