// Ported from Alive2: alive-tv/attrs/nonnull-intro.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    tt.return %p : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %ip, %c0 : i64
    %pois = ub.poison : !tt.ptr<i8>
    %r = arith.select %nn, %p, %pois : !tt.ptr<i8>
    tt.return %r : !tt.ptr<i8>
  }
}
