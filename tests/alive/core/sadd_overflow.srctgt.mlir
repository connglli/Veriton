// Ported from Alive2: alive-tv/sadd_overflow.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: i8, %b: i8) -> (i32, i1) {
    %aa = arith.extsi %a : i8 to i32
    %bb = arith.extsi %b : i8 to i32
    %a64 = arith.extsi %aa : i32 to i64
    %b64 = arith.extsi %bb : i32 to i64
    %s64 = arith.addi %a64, %b64 : i64
    %s32 = arith.trunci %s64 : i64 to i32
    %se = arith.extsi %s32 : i32 to i64
    %ov = arith.cmpi ne, %se, %s64 : i64
    tt.return %s32, %ov : i32, i1
  }
  tt.func public @tgt(%a: i8, %b: i8) -> (i32, i1) {
    %aa = arith.extsi %a : i8 to i32
    %bb = arith.extsi %b : i8 to i32
    %x = arith.addi %aa, %bb overflow<nsw> : i32
    %f = arith.constant false
    tt.return %x, %f : i32, i1
  }
}
