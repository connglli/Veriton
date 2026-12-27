// Ported from Alive2: alive-tv/attrs/dereferenceable_or_null6.srctgt.ll
// dereferenceable_or_null(4) + nonnull allows unconditional load of i32.
module {
  tt.func public @src(%p: !tt.ptr<i32>) {
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %ip, %c0 : i64
    llvm.intr.assume %nn : i1
    scf.if %nn {
      %_d = tt.load %p : !tt.ptr<i32>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) {
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %c0 = arith.constant 0 : i64
    %nn = arith.cmpi ne, %ip, %c0 : i64
    llvm.intr.assume %nn : i1
    %v = tt.load %p : !tt.ptr<i32>
    tt.return
  }
}
