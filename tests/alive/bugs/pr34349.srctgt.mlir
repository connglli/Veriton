// Ported from Alive2: alive-tv/bugs/pr34349.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%p: i8) -> i8 {
    %c71 = arith.constant 71 : i16
    %c8 = arith.constant 8 : i16
    %c1 = arith.constant 1 : i8
    %c7 = arith.constant 7 : i8
    %v3 = arith.extui %p : i8 to i16
    %v4 = arith.muli %v3, %c71 : i16
    %v5 = arith.shrui %v4, %c8 : i16
    %v6 = arith.trunci %v5 : i16 to i8
    %v7 = arith.subi %p, %v6 : i8
    %v8 = arith.shrui %v7, %c1 : i8
    %v9 = arith.extui %p : i8 to i16
    %v10 = arith.muli %v9, %c71 : i16
    %v11 = arith.shrui %v10, %c8 : i16
    %v12 = arith.trunci %v11 : i16 to i8
    %v13 = arith.addi %v12, %v8 : i8
    %v14 = arith.shrui %v13, %c7 : i8
    tt.return %v14 : i8
  }
  tt.func public @tgt(%p: i8) -> i8 {
    %c0 = arith.constant 0 : i8
    tt.return %c0 : i8
  }
}
