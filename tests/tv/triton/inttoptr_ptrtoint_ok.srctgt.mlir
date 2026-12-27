// Sound: ptr_to_int(int_to_ptr(x)) == x on 64-bit ints.
module {
  tt.func public @src(%x: i64) -> i64 {
    %p = tt.int_to_ptr %x : i64 -> !tt.ptr<f32>
    %r = tt.ptr_to_int %p : !tt.ptr<f32> -> i64
    tt.return %r : i64
  }
  tt.func public @tgt(%x: i64) -> i64 {
    tt.return %x : i64
  }
}
