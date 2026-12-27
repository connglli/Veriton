// Ported from Alive2: alive-tv/memory/umul_overflow-fail.srctgt.ll
// ERROR: Mismatch in global memory
// Unsigned vs signed multiplication overflow flags differ in memory.
module {
  tt.func public @src(%a: i16, %b: i16, %p: !tt.ptr<i8>) {
    %au = arith.extui %a : i16 to i32
    %bu = arith.extui %b : i16 to i32
    %full = arith.muli %au, %bu : i32
    %prod = arith.trunci %full : i32 to i16
    %c16 = arith.constant 16 : i32
    %hi = arith.shrui %full, %c16 : i32
    %z = arith.constant 0 : i32
    %ovf = arith.cmpi ne, %hi, %z : i32
    %p16 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i16>
    tt.store %p16, %prod : !tt.ptr<i16>
    %c2 = arith.constant 2 : i64
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i8>, i64
    %p2_1 = tt.bitcast %p2 : !tt.ptr<i8> -> !tt.ptr<i1>
    tt.store %p2_1, %ovf : !tt.ptr<i1>
    tt.return
  }
  tt.func public @tgt(%a: i16, %b: i16, %p: !tt.ptr<i8>) {
    %as = arith.extsi %a : i16 to i32
    %bs = arith.extsi %b : i16 to i32
    %full = arith.muli %as, %bs : i32
    %prod = arith.trunci %full : i32 to i16
    %sext = arith.extsi %prod : i16 to i32
    %ovf = arith.cmpi ne, %full, %sext : i32
    %p16 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i16>
    tt.store %p16, %prod : !tt.ptr<i16>
    %c2 = arith.constant 2 : i64
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i8>, i64
    %p2_1 = tt.bitcast %p2 : !tt.ptr<i8> -> !tt.ptr<i1>
    tt.store %p2_1, %ovf : !tt.ptr<i1>
    tt.return
  }
}
