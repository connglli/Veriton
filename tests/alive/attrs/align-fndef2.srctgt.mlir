// Ported from Alive2: alive-tv/attrs/align-fndef2.srctgt.ll
// ERROR: Source is more defined than target
// Returning a non-aligned pointer with align(4) (without noundef) is poison, not UB.
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %v = tt.load %p : !tt.ptr<i8>
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %rem = arith.andi %ip, %c3 : i64
    %aligned = arith.cmpi eq, %rem, %c0 : i64
    %pois = ub.poison : !tt.ptr<i8>
    %r = arith.select %aligned, %p, %pois : !tt.ptr<i8>
    tt.return %r : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %rem = arith.andi %ip, %c3 : i64
    %aligned = arith.cmpi eq, %rem, %c0 : i64
    llvm.intr.assume %aligned : i1
    %v = tt.load %p : !tt.ptr<i8>
    tt.return %p : !tt.ptr<i8>
  }
}
