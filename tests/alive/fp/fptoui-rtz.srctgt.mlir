// Ported from Alive2: alive-tv/fp/fptoui-rtz.srctgt.ll
// fptoui does rounding towards zero conversion when it ties
module {
  tt.func public @src() -> i32 {
    %c = arith.constant 3.150000e+01 : f32
    %v = arith.fptoui %c : f32 to i32
    tt.return %v : i32
  }
  tt.func public @tgt() -> i32 {
    %c = arith.constant 31 : i32
    tt.return %c : i32
  }
}
