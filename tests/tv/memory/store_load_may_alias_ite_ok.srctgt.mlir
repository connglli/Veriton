// Sound: intervening may-alias store unrolls into a pure-BV ite chain matching explicit pointer select.
module {
  tt.func public @src(%p: !tt.ptr<i32> {tt.divisibility = 4 : i32},
                     %q: !tt.ptr<i32> {tt.divisibility = 4 : i32},
                     %x: i32, %y: i32) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    tt.store %q, %y : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32> {tt.divisibility = 4 : i32},
                     %q: !tt.ptr<i32> {tt.divisibility = 4 : i32},
                     %x: i32, %y: i32) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    tt.store %q, %y : !tt.ptr<i32>
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %iq = tt.ptr_to_int %q : !tt.ptr<i32> -> i64
    %same = arith.cmpi eq, %ip, %iq : i64
    %r = arith.select %same, %y, %x : i32
    tt.return %r : i32
  }
}
