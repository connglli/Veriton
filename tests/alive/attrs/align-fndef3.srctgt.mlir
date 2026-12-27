// Ported from Alive2: alive-tv/attrs/align-fndef3.srctgt.ll
// %p is 4-byte aligned, so %p + 1 is never 4-byte aligned; align(4) return yields poison.
module {
  tt.func public @src(%p: !tt.ptr<i8> {tt.divisibility = 4 : i32}) -> !tt.ptr<i8> {
    %v = tt.load %p : !tt.ptr<i8>
    %c1 = arith.constant 1 : i64
    %q = tt.addptr %p, %c1 : !tt.ptr<i8>, i64
    %iq = tt.ptr_to_int %q : !tt.ptr<i8> -> i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %rem = arith.andi %iq, %c3 : i64
    %aligned = arith.cmpi eq, %rem, %c0 : i64
    %pois = ub.poison : !tt.ptr<i8>
    %r = arith.select %aligned, %q, %pois : !tt.ptr<i8>
    tt.return %r : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8> {tt.divisibility = 4 : i32}) -> !tt.ptr<i8> {
    %pois = ub.poison : !tt.ptr<i8>
    tt.return %pois : !tt.ptr<i8>
  }
}
