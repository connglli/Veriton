// Ported from Alive2: alive-tv/int2ptr/removal.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%c: !tt.ptr<i8>, %c2: i1) -> i32 {
    %ci = tt.ptr_to_int %c : !tt.ptr<i8> -> i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tobool = arith.cmpi ne, %ci, %c0 : i64
    cf.cond_br %tobool, ^if_then, ^exit(%c1 : i64)
  ^if_then:
    cf.br ^exit(%c0 : i64)
  ^exit(%d0: i64):
    %dead = tt.int_to_ptr %d0 : i64 -> !tt.ptr<i8>
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
  tt.func public @tgt(%c: !tt.ptr<i8>, %c2: i1) -> i32 {
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
