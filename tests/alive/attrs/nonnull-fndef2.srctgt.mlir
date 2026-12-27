// Ported from Alive2: alive-tv/attrs/nonnull-fndef2.srctgt.ll
// ERROR: Source is more defined than target
// Returning null with nonnull (without noundef) produces poison, not UB.
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %nn = arith.cmpi ne, %c0, %c0 : i64
    %pois = ub.poison : !tt.ptr<i8>
    %r = arith.select %nn, %null, %pois : !tt.ptr<i8>
    tt.return %r : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %pois = ub.poison : !tt.ptr<i8>
    tt.return %pois : !tt.ptr<i8>
  }
}
