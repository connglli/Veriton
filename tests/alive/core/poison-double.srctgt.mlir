// Ported from Alive2: alive-tv/poison-double.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: i8, %p: !tt.ptr<i8>) -> i8 {
    %d = tt.load %p : !tt.ptr<i8>
    %x = arith.divui %a, %d : i8
    %y = arith.divui %a, %d : i8
    %z = arith.addi %x, %y : i8
    tt.return %z : i8
  }
  tt.func public @tgt(%a: i8, %p: !tt.ptr<i8>) -> i8 {
    %d = tt.load %p : !tt.ptr<i8>
    %x = arith.divui %a, %d : i8
    %z = arith.addi %x, %x : i8
    tt.return %z : i8
  }
}
