// Ported from Alive2: alive-tv/attrs/nonnull.src.ll
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> i1 {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %ip, %c0 : i64
    llvm.intr.assume %nn : i1
    %c = arith.cmpi eq, %ip, %c0 : i64
    tt.return %c : i1
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> i1 {
    %f = arith.constant false
    tt.return %f : i1
  }
}
