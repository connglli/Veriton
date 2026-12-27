// Ported from Alive2: alive-tv/memory/glb-anonymous-2.src.ll
module {
  tt.func public @src(%p0: !tt.ptr<i32>, %px: !tt.ptr<i32>, %p1: !tt.ptr<i32>) -> i32 {
    %a = tt.load %p0 : !tt.ptr<i32>
    %b = tt.load %px : !tt.ptr<i32>
    %c = tt.load %p1 : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %ea = arith.cmpi eq, %a, %c1 : i32
    %eb = arith.cmpi eq, %b, %c2 : i32
    %ec = arith.cmpi eq, %c, %c3 : i32
    llvm.intr.assume %ea : i1
    llvm.intr.assume %eb : i1
    llvm.intr.assume %ec : i1
    %c100 = arith.constant 100 : i32
    %c10 = arith.constant 10 : i32
    %p = arith.muli %c100, %a : i32
    %q = arith.muli %c10, %b : i32
    %res0 = arith.addi %p, %q : i32
    %res = arith.addi %res0, %c : i32
    tt.return %res : i32
  }
  tt.func public @tgt(%p0: !tt.ptr<i32>, %px: !tt.ptr<i32>, %p1: !tt.ptr<i32>) -> i32 {
    // Reordered loads
    %b = tt.load %px : !tt.ptr<i32>
    %c = tt.load %p1 : !tt.ptr<i32>
    %a = tt.load %p0 : !tt.ptr<i32>
    %c123 = arith.constant 123 : i32
    tt.return %c123 : i32
  }
}
