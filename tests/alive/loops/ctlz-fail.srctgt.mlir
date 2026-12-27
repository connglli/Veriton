// Ported from Alive2: alive-tv/loops/ctlz-fail.srctgt.ll
// TEST-ARGS: --unroll=6
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %mask = arith.constant 8388608 : i32
    cf.br ^loop(%x : i32)
  ^loop(%v: i32):
    %m = arith.andi %v, %mask : i32
    %cmp = arith.cmpi eq, %m, %c0 : i32
    %next = arith.shli %v, %c1 : i32
    cf.cond_br %cmp, ^loop(%next : i32), ^exit(%v : i32)
  ^exit(%res: i32):
    tt.return %res : i32
  }
  tt.func public @tgt(%x: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %mask = arith.constant 8388608 : i32
    %low = arith.constant 8388607 : i32
    %off = arith.constant -7 : i32
    %m = arith.andi %x, %mask : i32
    %cmp = arith.cmpi eq, %m, %c0 : i32
    cf.cond_br %cmp, ^then, ^exit(%x : i32)
  ^then:
    %v5 = arith.andi %x, %low : i32
    %v6 = math.ctlz %v5 : i32
    %v7 = arith.addi %v6, %off overflow<nsw> : i32
    %v8 = arith.shli %x, %v7 : i32
    cf.br ^exit(%v8 : i32)
  ^exit(%res: i32):
    tt.return %res : i32
  }
}
