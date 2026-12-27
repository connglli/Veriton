// Ported from Alive2: alive-tv/attrs/align-fndef.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<i8> {tt.divisibility = 4 : i32}) -> i8 {
    %v = tt.load %p : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @tgt(%p: !tt.ptr<i8> {tt.divisibility = 4 : i32}) -> i8 {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %rem = arith.andi %ip, %c3 : i64
    %aligned = arith.cmpi eq, %rem, %c0 : i64
    llvm.intr.assume %aligned : i1
    %v = tt.load %p : !tt.ptr<i8>
    tt.return %v : i8
  }
}
