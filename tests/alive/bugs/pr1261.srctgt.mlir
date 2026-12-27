// Ported from Alive2: alive-tv/bugs/pr1261.srctgt.ll
module {
  tt.func public @src(%zzz: i31) -> i16 {
    %c16384 = arith.constant 16384 : i32
    %c15 = arith.constant 15 : i32
    %A = arith.extsi %zzz : i31 to i32
    %B = arith.addi %A, %c16384 : i32
    %C = arith.shrui %B, %c15 : i32
    %D = arith.trunci %C : i32 to i16
    tt.return %D : i16
  }
  tt.func public @tgt(%zzz: i31) -> i16 {
    %c16384 = arith.constant 16384 : i32
    %c15 = arith.constant 15 : i32
    %A1 = arith.extui %zzz : i31 to i32
    %B = arith.addi %A1, %c16384 : i32
    %C = arith.shrui %B, %c15 : i32
    %D = arith.trunci %C : i32 to i16
    tt.return %D : i16
  }
}
