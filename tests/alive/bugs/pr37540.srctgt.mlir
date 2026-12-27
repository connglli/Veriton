// Ported from Alive2: alive-tv/bugs/pr37540.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%arg: !tt.ptr<i64>, %arg2: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    cf.cond_br %arg2, ^bb1, ^bb2
  ^bb1:
    %load1 = tt.load %arg : !tt.ptr<i64>
    %cmp1 = arith.cmpi eq, %load1, %c0 : i64
    tt.return %cmp1 : i1
  ^bb2:
    %load2 = tt.load %arg : !tt.ptr<i64>
    %nn = arith.cmpi ne, %load2, %c0 : i64
    llvm.intr.assume %nn : i1
    %cmp2 = arith.cmpi eq, %load2, %c0 : i64
    tt.return %cmp2 : i1
  }
  tt.func public @tgt(%arg: !tt.ptr<i64>, %arg2: i1) -> i1 {
    %false = arith.constant false
    cf.cond_br %arg2, ^bb1, ^bb2
  ^bb1:
    tt.return %false : i1
  ^bb2:
    tt.return %false : i1
  }
}
