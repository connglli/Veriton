// Ported from Alive2: alive-tv/attrs/memory-none-constglobal-src.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>) -> i32 {
    %x = tt.load %a : !tt.ptr<i32>
    %y = tt.load %b : !tt.ptr<i32>
    %r = arith.addi %x, %y : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>) -> i32 {
    %x = tt.load %a : !tt.ptr<i32>
    %y = tt.load %b : !tt.ptr<i32>
    %r = arith.subi %x, %y : i32
    tt.return %r : i32
  }
}
