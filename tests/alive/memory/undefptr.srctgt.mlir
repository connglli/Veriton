// Ported from Alive2: alive-tv/memory/undefptr.src.ll
module {
  tt.func public @src() {
    %a = ub.poison : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %b = tt.addptr %a, %c1 : !tt.ptr<i32>, i32
    %v = ub.poison : i32
    tt.store %b, %v : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt() {
    %a = ub.poison : !tt.ptr<i32>
    %c1 = arith.constant 1 : i32
    %b = tt.addptr %a, %c1 : !tt.ptr<i32>, i32
    %v = ub.poison : i32
    tt.store %b, %v : !tt.ptr<i32>
    %f = arith.constant false
    llvm.intr.assume %f : i1
    tt.return
  }
}
