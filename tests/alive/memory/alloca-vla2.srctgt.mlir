// Ported from Alive2: alive-tv/memory/alloca-vla2.srctgt.ll
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 1 : i32} {
  tt.func public @src(%parm: i32) {
    %c0 = arith.constant 0 : i32
    %c = arith.cmpi eq, %parm, %c0 : i32
    scf.if %c {
      scf.yield
    } else {
      %c1 = arith.constant 1 : i32
      %x = arith.shli %parm, %c1 overflow<nsw> : i32
      %al = ttg.local_alloc : () -> !ttg.memdesc<1xi8, #shared, #smem, mutable>
      ttg.local_dealloc %al : !ttg.memdesc<1xi8, #shared, #smem, mutable>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%parm: i32) {
    %c0 = arith.constant 0 : i32
    %c = arith.cmpi eq, %parm, %c0 : i32
    scf.if %c {
      scf.yield
    } else {
      scf.yield
    }
    tt.return
  }
}
