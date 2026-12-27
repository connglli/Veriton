// Ported from Alive2: alive-tv/attrs/dereferenceable-align-fail2.srctgt.ll
// ERROR: Source is more defined than target
// Without align(4), speculating an align-4 load out of a branch introduces UB when %c is false.
module {
  tt.func public @src(%c: i1, %p: !tt.ptr<i32>) {
    %_deref = tt.load %p : !tt.ptr<i32>
    scf.if %c {
      %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
      %c3 = arith.constant 3 : i64
      %c0 = arith.constant 0 : i64
      %rem = arith.andi %ip, %c3 : i64
      %al = arith.cmpi eq, %rem, %c0 : i64
      llvm.intr.assume %al : i1
      %v = tt.load %p : !tt.ptr<i32>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%c: i1, %p: !tt.ptr<i32>) {
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %rem = arith.andi %ip, %c3 : i64
    %al = arith.cmpi eq, %rem, %c0 : i64
    llvm.intr.assume %al : i1
    %v = tt.load %p : !tt.ptr<i32>
    tt.return
  }
}
