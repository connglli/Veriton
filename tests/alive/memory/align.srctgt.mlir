// Ported from Alive2: alive-tv/memory/align.src.ll
module {
  tt.func public @src(%a: !tt.ptr<i32>) -> (i32, i64) {
    %v = tt.load %a : !tt.ptr<i32>
    %ptrint = tt.ptr_to_int %a : !tt.ptr<i32> -> i64
    %c31 = arith.constant 31 : i64
    %c0 = arith.constant 0 : i64
    %masked = arith.andi %ptrint, %c31 : i64
    %cond = arith.cmpi eq, %masked, %c0 : i64
    llvm.intr.assume %cond : i1
    %c32 = arith.constant 32 : i64
    %rem = arith.remui %ptrint, %c32 : i64
    tt.return %v, %rem : i32, i64
  }
  tt.func public @tgt(%a: !tt.ptr<i32>) -> (i32, i64) {
    %v = tt.load %a : !tt.ptr<i32>
    %ptrint = tt.ptr_to_int %a : !tt.ptr<i32> -> i64
    %c31 = arith.constant 31 : i64
    %c0 = arith.constant 0 : i64
    %masked = arith.andi %ptrint, %c31 : i64
    %cond = arith.cmpi eq, %masked, %c0 : i64
    llvm.intr.assume %cond : i1
    tt.return %v, %c0 : i32, i64
  }
}
