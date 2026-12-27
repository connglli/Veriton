// Ported from Alive2: alive-tv/bugs/pr1244.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%a: i32, %b: i32) -> i1 {
    %t1 = arith.cmpi slt, %a, %b : i32
    %t2 = arith.cmpi eq, %a, %b : i32
    %r = arith.ori %t1, %t2 : i1
    tt.return %r : i1
  }
  tt.func public @tgt(%a: i32, %b: i32) -> i1 {
    %r = arith.cmpi ule, %a, %b : i32
    tt.return %r : i1
  }
}
