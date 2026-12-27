// Ported from Alive2: alive-tv/attrs/noundef_range.srctgt.ll
// TEST-ARGS: --allow-poison-input
// i8 noundef range(-32, -16) has upper bits 0xE, so trunc nuw nsw i8 -> i4 is poison.
module {
  tt.func public @src(%c: i1, %x: i8) -> i1 {
    %cm32 = arith.constant -32 : i8
    %c16 = arith.constant 16 : i8
    %d = arith.subi %x, %cm32 : i8
    %in = arith.cmpi ult, %d, %c16 : i8
    llvm.intr.assume %in : i1
    // trunc nuw nsw i8 %x to i4
    %t4 = arith.trunci %x : i8 to i4
    %zext = arith.extui %t4 : i4 to i8
    %sext = arith.extsi %t4 : i4 to i8
    %nuw_ok = arith.cmpi eq, %zext, %x : i8
    %nsw_ok = arith.cmpi eq, %sext, %x : i8
    %ok = arith.andi %nuw_ok, %nsw_ok : i1
    %p4 = ub.poison : i4
    %v5 = arith.select %ok, %t4, %p4 : i4
    %c3 = arith.constant 3 : i4
    %v6 = arith.select %c, %c3, %v5 : i4
    %v7 = arith.trunci %v6 : i4 to i1
    tt.return %v7 : i1
  }
  tt.func public @tgt(%c: i1, %x: i8) -> i1 {
    %cm32 = arith.constant -32 : i8
    %c16 = arith.constant 16 : i8
    %d = arith.subi %x, %cm32 : i8
    %in = arith.cmpi ult, %d, %c16 : i8
    llvm.intr.assume %in : i1
    %v5 = arith.trunci %x : i8 to i1
    %v6 = arith.ori %c, %v5 : i1
    tt.return %v6 : i1
  }
}
