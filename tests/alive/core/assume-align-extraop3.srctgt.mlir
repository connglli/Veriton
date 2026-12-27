// Ported from Alive2: alive-tv/assume/align-extraop3.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%ptr: !tt.ptr<i8> {tt.divisibility = 4 : i32}) {
    tt.return
  }
  tt.func public @tgt(%ptr: !tt.ptr<i8> {tt.divisibility = 4 : i32}) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ptr2 = tt.addptr %ptr, %c1 : !tt.ptr<i8>, i64
    %pi = tt.ptr_to_int %ptr2 : !tt.ptr<i8> -> i64
    %adj = arith.subi %pi, %c2 : i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %m = arith.andi %adj, %c3 : i64
    %ok = arith.cmpi eq, %m, %c0 : i64
    llvm.intr.assume %ok : i1
    tt.return
  }
}
