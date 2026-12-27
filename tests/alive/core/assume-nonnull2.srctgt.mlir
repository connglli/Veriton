// Ported from Alive2: alive-tv/assume/nonnull2.srctgt.ll
module {
  tt.func public @src(%ptr: !tt.ptr<i8>) {
    %pi = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %pi, %c0 : i64
    llvm.intr.assume %nn : i1
    tt.return
  }
  tt.func public @tgt(%ptr: !tt.ptr<i8>) {
    %pi = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %pi, %c0 : i64
    llvm.intr.assume %nn : i1
    tt.return
  }
}
