// Ported from Alive2: alive-tv/attrs/nonnull-remove.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %ip, %c0 : i64
    llvm.intr.assume %nn : i1
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    tt.return %null : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    tt.return %null : !tt.ptr<i8>
  }
}
