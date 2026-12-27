// Ported from Alive2: alive-tv/attrs/metadata-nonnull.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<i64>, %p2: !tt.ptr<i64>) {
    %a = tt.load %p : !tt.ptr<i64>
    %c0 = arith.constant 0 : i64
    %c1 = arith.cmpi ne, %a, %c0 : i64
    llvm.intr.assume %c1 : i1
    %b = tt.load %p2 : !tt.ptr<i64>
    %c2 = arith.cmpi ne, %b, %c0 : i64
    llvm.intr.assume %c2 : i1
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i64>, %p2: !tt.ptr<i64>) {
    %a = tt.load %p : !tt.ptr<i64>
    %b = tt.load %p2 : !tt.ptr<i64>
    %c0 = arith.constant 0 : i64
    %c1 = arith.cmpi ne, %a, %c0 : i64
    %c2 = arith.cmpi ne, %b, %c0 : i64
    llvm.intr.assume %c1 : i1
    llvm.intr.assume %c2 : i1
    tt.return
  }
}
