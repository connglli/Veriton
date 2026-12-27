// Ported from Alive2: alive-tv/constexpr/ptrdiff.src.ll
module {
  tt.func public @src(%g: !tt.ptr<i8>, %h: !tt.ptr<i8>) -> i64 {
    %c1 = arith.constant 1 : i64
    %g1 = tt.addptr %g, %c1 : !tt.ptr<i8>, i64
    %ig1 = tt.ptr_to_int %g1 : !tt.ptr<i8> -> i64
    %ih = tt.ptr_to_int %h : !tt.ptr<i8> -> i64
    %d = arith.subi %ig1, %ih : i64
    tt.return %d : i64
  }
  tt.func public @tgt(%g: !tt.ptr<i8>, %h: !tt.ptr<i8>) -> i64 {
    %ig = tt.ptr_to_int %g : !tt.ptr<i8> -> i64
    %ih = tt.ptr_to_int %h : !tt.ptr<i8> -> i64
    %d = arith.subi %ig, %ih : i64
    %c1 = arith.constant 1 : i64
    %r = arith.addi %d, %c1 : i64
    tt.return %r : i64
  }
}
