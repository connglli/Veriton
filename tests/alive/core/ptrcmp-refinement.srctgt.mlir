// Ported from Alive2: alive-tv/ptrcmp/refinement.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%in: !tt.ptr<i8>) -> !tt.ptr<i8> {
    %i = tt.ptr_to_int %in : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %c = arith.cmpi eq, %i, %c0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    %r = arith.select %c, %null, %in : !tt.ptr<i8>
    tt.return %r : !tt.ptr<i8>
  }
  tt.func public @tgt(%in: !tt.ptr<i8>) -> !tt.ptr<i8> {
    tt.return %in : !tt.ptr<i8>
  }
}
