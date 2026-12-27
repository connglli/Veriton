// Ported from Alive2: alive-tv/attrs/returned-2.srctgt.ll
module {
  tt.func public @f1(%x: i32) -> i32 {
    %c10 = arith.constant 10 : i32
    %c = arith.cmpi eq, %x, %c10 : i32
    %r = scf.if %c -> (i32) {
      scf.yield %c10 : i32
    } else {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    }
    tt.return %r : i32
  }
  tt.func public @f2(%x: i32) -> i32 {
    %c10 = arith.constant 10 : i32
    %c = arith.cmpi eq, %x, %c10 : i32
    %r = scf.if %c -> (i32) {
      %p = ub.poison : i32
      scf.yield %p : i32
    } else {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    }
    tt.return %r : i32
  }
}
