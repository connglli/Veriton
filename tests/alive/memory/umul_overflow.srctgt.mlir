// Ported from Alive2: alive-tv/memory/umul_overflow.srctgt.ll
module {
  tt.func public @src(%a: i32, %b: i32, %p: !tt.ptr<i8>) {
    %prod = arith.muli %a, %b : i32
    %hi = tt.mulhiui %a, %b : i32
    %z = arith.constant 0 : i32
    %ovf = arith.cmpi ne, %hi, %z : i32
    %p32 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p32, %prod : !tt.ptr<i32>
    %c4 = arith.constant 4 : i64
    %p4 = tt.addptr %p, %c4 : !tt.ptr<i8>, i64
    %p4_1 = tt.bitcast %p4 : !tt.ptr<i8> -> !tt.ptr<i1>
    tt.store %p4_1, %ovf : !tt.ptr<i1>
    tt.return
  }
  tt.func public @tgt(%a: i32, %b: i32, %p: !tt.ptr<i8>) {
    %a64 = arith.extui %a : i32 to i64
    %b64 = arith.extui %b : i32 to i64
    %full = arith.muli %a64, %b64 : i64
    %prod = arith.trunci %full : i64 to i32
    %c32 = arith.constant 32 : i64
    %hi = arith.shrui %full, %c32 : i64
    %z64 = arith.constant 0 : i64
    %ovf = arith.cmpi ne, %hi, %z64 : i64
    %p32 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
    tt.store %p32, %prod : !tt.ptr<i32>
    %c4 = arith.constant 4 : i64
    %p4 = tt.addptr %p, %c4 : !tt.ptr<i8>, i64
    %p4_1 = tt.bitcast %p4 : !tt.ptr<i8> -> !tt.ptr<i1>
    tt.store %p4_1, %ovf : !tt.ptr<i1>
    tt.return
  }
}
