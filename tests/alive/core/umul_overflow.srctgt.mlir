// Ported from Alive2: alive-tv/umul_overflow.srctgt.ll
module {
  tt.func public @src(%a: i32, %b: i32) {
    %ae = arith.extui %a : i32 to i64
    %be = arith.extui %b : i32 to i64
    %prod = arith.muli %ae, %be : i64
    tt.return
  }
  tt.func public @tgt(%a: i32, %b: i32) {
    tt.return
  }
}
