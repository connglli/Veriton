// Ported from Alive2: alive-tv/bugs/pr49688.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%g: i32, %h: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c7 = arith.constant 7 : i32
    %true = arith.constant true
    %cmp = arith.cmpi slt, %g, %c0 : i32
    %shr = arith.shrsi %c7, %h : i32
    %cmp1 = arith.cmpi sgt, %g, %shr : i32
    %v0 = arith.select %cmp, %true, %cmp1 : i1
    %lor = arith.extui %v0 : i1 to i32
    tt.return %lor : i32
  }
  tt.func public @tgt(%g: i32, %h: i32) -> i32 {
    %c7 = arith.constant 7 : i32
    %shr = arith.shrui %c7, %h : i32
    %v0 = arith.cmpi ult, %shr, %g : i32
    %lor = arith.extui %v0 : i1 to i32
    tt.return %lor : i32
  }
}
