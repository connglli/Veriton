// Ported from Alive2: alive-tv/memory/ptrmask.srctgt.ll
module {
  tt.func public @src(%p0: !tt.ptr<i8> {tt.divisibility = 8 : i32}) -> i1 {
    %i0 = tt.ptr_to_int %p0 : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nonnull = arith.cmpi ne, %i0, %c0 : i64
    llvm.intr.assume %nonnull : i1
    %c1 = arith.constant 1 : i64
    %p = tt.addptr %p0, %c1 : !tt.ptr<i8>, i64
    %ip = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %mask = arith.constant -8 : i64
    %iq = arith.andi %ip, %mask : i64
    %q = tt.int_to_ptr %iq : i64 -> !tt.ptr<i8>
    %int = tt.ptr_to_int %q : !tt.ptr<i8> -> i64
    %r = arith.cmpi ne, %int, %c0 : i64
    tt.return %r : i1
  }
  tt.func public @tgt(%p0: !tt.ptr<i8> {tt.divisibility = 8 : i32}) -> i1 {
    %i0 = tt.ptr_to_int %p0 : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %nonnull = arith.cmpi ne, %i0, %c0 : i64
    llvm.intr.assume %nonnull : i1
    %t = arith.constant true
    tt.return %t : i1
  }
}
