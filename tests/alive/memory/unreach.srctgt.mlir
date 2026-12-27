// Ported from Alive2: alive-tv/memory/unreach.srctgt.ll
module {
  tt.func public @src(%a: !tt.ptr<i8>) {
    %p = ub.poison : i32
    %z = arith.constant 0 : i32
    %tobool = arith.cmpi eq, %p, %z : i32
    scf.if %tobool {
      %v = tt.load %a : !tt.ptr<i8>
      scf.yield
    } else {
      %f = arith.constant false
      llvm.intr.assume %f : i1
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%a: !tt.ptr<i8>) {
    %f = arith.constant false
    llvm.intr.assume %f : i1
    tt.return
  }
}
