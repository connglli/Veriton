// Ported from Alive2: alive-tv/loops/critical-edges-fail.srctgt.ll
// TEST-ARGS: --unroll=2
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i8>, %choice: i32) -> !tt.ptr<i8> {
    %c0_i64 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0_i64 : i64 -> !tt.ptr<i8>
    %cm1 = arith.constant -1 : i32
    %c40 = arith.constant 40 : i32
    cf.br ^while_cond(%p : !tt.ptr<i8>)
  ^while_cond(%foo: !tt.ptr<i8>):
    %is_m1 = arith.cmpi eq, %choice, %cm1 : i32
    cf.cond_br %is_m1, ^while_end(%foo : !tt.ptr<i8>), ^sw_chk40
  ^sw_chk40:
    %is_40 = arith.cmpi eq, %choice, %c40 : i32
    cf.cond_br %is_40, ^land_end, ^while_body
  ^land_end:
    cf.br ^while_end(%foo : !tt.ptr<i8>)
  ^while_body:
    cf.br ^while_cond(%null : !tt.ptr<i8>)
  ^while_end(%ret: !tt.ptr<i8>):
    tt.return %ret : !tt.ptr<i8>
  }
  tt.func public @tgt(%p: !tt.ptr<i8>, %choice: i32) -> !tt.ptr<i8> {
    %c0 = arith.constant 0 : i64
    %null = tt.int_to_ptr %c0 : i64 -> !tt.ptr<i8>
    tt.return %null : !tt.ptr<i8>
  }
}
