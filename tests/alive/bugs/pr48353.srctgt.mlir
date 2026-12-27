// Ported from Alive2: alive-tv/bugs/pr48353.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%aj: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %true = arith.constant true
    %cmp_i = arith.cmpi sgt, %aj, %c1 : i32
    %aj_op = arith.shrui %c3, %aj : i32
    %op2 = arith.andi %aj_op, %c1 : i32
    %cmp41 = arith.cmpi ne, %op2, %c0 : i32
    %cmp4 = arith.select %cmp_i, %true, %cmp41 : i1
    %conv5 = arith.extui %cmp4 : i1 to i32
    tt.return %conv5 : i32
  }
  tt.func public @tgt(%aj: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %cmp_i = arith.cmpi sgt, %aj, %c1 : i32
    %aj_op = arith.shrui %c3, %aj : i32
    %op2 = arith.andi %aj_op, %c1 : i32
    %cmp41 = arith.cmpi ne, %op2, %c0 : i32
    %cmp4 = arith.ori %cmp_i, %cmp41 : i1
    %conv5 = arith.extui %cmp4 : i1 to i32
    tt.return %conv5 : i32
  }
}
