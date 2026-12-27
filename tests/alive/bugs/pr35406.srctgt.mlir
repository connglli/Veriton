// Ported from Alive2: alive-tv/bugs/pr35406.srctgt.ll
// TEST-ARGS: --unroll=6
// ERROR: Source is more defined than target
module {
  tt.func public @src(%p: !tt.ptr<i64>, %p1: !tt.ptr<i64>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cm1 = arith.constant -1 : i32
    %c7 = arith.constant 7 : i32
    %c8 = arith.constant 8 : i32
    %c9 = arith.constant 9 : i32
    %c14 = arith.constant 14 : i32
    %c51 = arith.constant 51 : i32
    %c129 = arith.constant 129 : i32
    %c60392 = arith.constant 60392 : i32
    %c63864 = arith.constant 63864 : i32
    %false = arith.constant false
    cf.br ^loop1(%c8, %c63864, %c51 : i32, i32, i32)
  ^loop1(%local_0: i32, %local_2: i32, %local_3: i32):
    %v0 = arith.divui %c14, %local_0 : i32
    %v1 = arith.cmpi ugt, %local_0, %c14 : i32
    cf.cond_br %v1, ^exit, ^general_case24
  ^general_case24:
    %v2 = arith.divui %c60392, %v0 : i32
    cf.br ^loop2_exit(%local_2, %local_3 : i32, i32)
  ^loop2_exit(%local_2_43: i32, %local_3_44: i32):
    %v9 = arith.addi %local_0, %c1 overflow<nsw, nuw> : i32
    %v10 = arith.cmpi ugt, %local_0, %c129 : i32
    cf.cond_br %v10, ^exit, ^loop1(%v9, %local_2_43, %local_3_44 : i32, i32, i32)
  ^exit:
    tt.return %c0 : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i64>, %p1: !tt.ptr<i64>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c14 = arith.constant 14 : i32
    %c60392 = arith.constant 60392 : i32
    %false = arith.constant false
    cf.br ^loop1(%c8 : i32)
  ^loop1(%local_0: i32):
    %v0 = arith.divui %c14, %local_0 : i32
    %v1 = arith.divui %c60392, %v0 : i32
    %v2 = arith.extui %v1 : i32 to i64
    %v3 = arith.cmpi ugt, %local_0, %c14 : i32
    cf.cond_br %v3, ^exit, ^general_case24
  ^general_case24:
    cf.br ^loop2_exit
  ^loop2_exit:
    %v7 = arith.addi %local_0, %c1 overflow<nsw, nuw> : i32
    cf.br ^loop1(%v7 : i32)
  ^exit:
    tt.return %c0 : i32
  }
}
