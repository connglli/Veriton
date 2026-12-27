// Ported from Alive2: alive-tv/fp/fptoui-nonpoison.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src() -> i32 {
    %c = arith.constant 3.150000e+01 : f32
    %v = arith.fptoui %c : f32 to i32
    tt.return %v : i32
  }
  tt.func public @tgt() -> i32 {
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
