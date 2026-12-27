// Ported from Alive2: alive-tv/bugs/pr1107.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%A: i8, %B: i8) -> i1 {
    %a = arith.extui %A : i8 to i32
    %b = arith.extui %B : i8 to i32
    %c = arith.cmpi sgt, %a, %b : i32
    tt.return %c : i1
  }
  tt.func public @tgt(%A: i8, %B: i8) -> i1 {
    %c = arith.cmpi sgt, %A, %B : i8
    tt.return %c : i1
  }
}
