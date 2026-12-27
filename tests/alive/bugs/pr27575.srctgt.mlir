// Ported from Alive2: alive-tv/bugs/pr27575.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%shr: i32) -> f64 {
    %c0 = arith.constant 0 : i32
    %half = arith.constant 5.000000e-01 : f64
    %cmp = arith.cmpi sgt, %shr, %c0 : i32
    %conv = arith.sitofp %shr : i32 to f64
    %cond = arith.select %cmp, %conv, %half : f64
    tt.return %cond : f64
  }
  tt.func public @tgt(%shr: i32) -> f64 {
    %c0 = arith.constant 0 : i32
    %v0 = arith.cmpi sgt, %shr, %c0 : i32
    %v1 = arith.select %v0, %shr, %c0 : i32
    %v2 = arith.sitofp %v1 : i32 to f64
    tt.return %v2 : f64
  }
}
