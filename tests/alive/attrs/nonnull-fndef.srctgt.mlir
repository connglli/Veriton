// Ported from Alive2: alive-tv/attrs/nonnull-fndef.srctgt.ll
// ERROR: Source is more defined than target
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %ip, %c0 : i64
    llvm.intr.assume %nn : i1
    tt.return %p : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    %pois = ub.poison : !tt.ptr<i8>
    tt.return %pois : !tt.ptr<i8>
  }
}
