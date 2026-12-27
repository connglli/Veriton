// Ported from Alive2: alive-tv/memory/align3.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i16> {tt.divisibility = 4 : i32}) -> i16 {
    %a = tt.load %p : !tt.ptr<i16>
    %c1 = arith.constant 1 : i32
    %p2 = tt.addptr %p, %c1 : !tt.ptr<i16>, i32
    %b = tt.load %p2 : !tt.ptr<i16>
    %x = arith.xori %a, %b : i16
    tt.return %x : i16
  }
  tt.func public @tgt(%p: !tt.ptr<i16> {tt.divisibility = 4 : i32}) -> i16 {
    %z = arith.constant 0 : i16
    tt.return %z : i16
  }
}
