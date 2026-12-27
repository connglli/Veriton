// Ported from Alive2: alive-tv/memory/ptr_alias.srctgt.ll
module {
  tt.func public @src(%a: !tt.ptr<i32>, %cmp: i1) {
    llvm.intr.assume %cmp : i1
    %z = arith.constant 0 : i32
    tt.store %a, %z : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%a: !tt.ptr<i32>, %cmp: i1) {
    scf.if %cmp {
      scf.yield
    } else {
      %a64 = tt.bitcast %a : !tt.ptr<i32> -> !tt.ptr<i64>
      %z64 = arith.constant 0 : i64
      tt.store %a64, %z64 : !tt.ptr<i64>
      scf.yield
    }
    %z = arith.constant 0 : i32
    tt.store %a, %z : !tt.ptr<i32>
    tt.return
  }
}
