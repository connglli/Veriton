// Ported from Alive2: alive-tv/memory/storeptr-fail-2.src.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%x: !tt.ptr<i64>, %y: !tt.ptr<i8>) {
    %iy = tt.ptr_to_int %y : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %iy, %c0 : i64
    llvm.intr.assume %nn : i1
    tt.store %x, %iy : !tt.ptr<i64>
    tt.return
  }
  tt.func public @tgt(%x: !tt.ptr<i64>, %y: !tt.ptr<i8>) {
    %iy = tt.ptr_to_int %y : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %iy, %c0 : i64
    llvm.intr.assume %nn : i1
    tt.store %x, %c0 : !tt.ptr<i64>
    tt.return
  }
}
