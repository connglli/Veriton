// Ported from Alive2: alive-tv/loops/nested-sink-exit.srctgt.ll
// TEST-ARGS: --unroll=1
module {
  tt.func public @src(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %false = arith.constant false
    cf.br ^outer(%c0 : i32)
  ^outer(%r: i32):
    %done = arith.cmpi eq, %n, %c0 : i32
    cf.cond_br %done, ^exit, ^inner_latch
  ^inner_latch:
    cf.cond_br %false, ^inner_body, ^outer(%c0 : i32)
  ^inner_body:
    cf.br ^inner_latch
  ^exit:
    tt.return %r : i32
  }
  tt.func public @tgt(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c = arith.cmpi eq, %n, %c0 : i32
    cf.cond_br %c, ^a, ^b
  ^a:
    tt.return %c0 : i32
  ^b:
    tt.return %c0 : i32
  }
}
