// Ported from Alive2: alive-tv/assume/nonnull-twovars.srctgt.ll
module {
  tt.func public @src(%ptr: !tt.ptr<i8>, %ptr2: !tt.ptr<i8>) {
    %c0 = arith.constant 0 : i64
    %p1 = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %p2 = tt.ptr_to_int %ptr2 : !tt.ptr<i8> -> i64
    %n1 = arith.cmpi ne, %p1, %c0 : i64
    %n2 = arith.cmpi ne, %p2, %c0 : i64
    llvm.intr.assume %n1 : i1
    llvm.intr.assume %n2 : i1
    tt.return
  }
  tt.func public @tgt(%ptr: !tt.ptr<i8>, %ptr2: !tt.ptr<i8>) {
    %c0 = arith.constant 0 : i64
    %p1 = tt.ptr_to_int %ptr : !tt.ptr<i8> -> i64
    %p2 = tt.ptr_to_int %ptr2 : !tt.ptr<i8> -> i64
    %n1 = arith.cmpi ne, %p1, %c0 : i64
    %n2 = arith.cmpi ne, %p2, %c0 : i64
    %both = arith.andi %n1, %n2 : i1
    llvm.intr.assume %both : i1
    tt.return
  }
}
