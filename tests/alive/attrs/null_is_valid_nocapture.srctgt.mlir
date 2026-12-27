// Ported from Alive2: alive-tv/attrs/null_is_valid_nocapture.srctgt.ll
module {
  tt.func public @src(%C: i1, %P: !tt.ptr<i8>) -> i8 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %P2 = arith.select %C, %P, %null : !tt.ptr<i8>
    %V = tt.load %P2 : !tt.ptr<i8>
    tt.return %V : i8
  }
  tt.func public @tgt(%C: i1, %P: !tt.ptr<i8>) -> i8 {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %P2 = arith.select %C, %P, %null : !tt.ptr<i8>
    %V = tt.load %P2 : !tt.ptr<i8>
    tt.return %V : i8
  }
}
