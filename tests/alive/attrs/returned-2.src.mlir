// Ported from Alive2: alive-tv/attrs/returned-2.srctgt.ll
module {
  tt.func public @f1(%x: i32) -> i32 {
    %c10 = arith.constant 10 : i32
    %c = arith.cmpi eq, %x, %c10 : i32
    %r = scf.if %c -> (i32) {
      scf.yield %x : i32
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
      %c11 = arith.constant 11 : i32
      // returned %x requires return value == %x (UB when %x == 10 and returning 11)
      %ok = arith.cmpi eq, %c11, %x : i32
      llvm.intr.assume %ok : i1
      scf.yield %c11 : i32
    } else {
      %z = arith.constant 0 : i32
      scf.yield %z : i32
    }
    tt.return %r : i32
  }
}
