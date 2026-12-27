// Ported from Alive2: alive-tv/memory/ptr2int-poison.ident.ll
module {
  tt.func public @fn() -> i8 {
    %p = ub.poison : !tt.ptr<i8>
    %i64 = tt.ptr_to_int %p : !tt.ptr<i8> -> i64
    %i = arith.trunci %i64 : i64 to i8
    tt.return %i : i8
  }
}
