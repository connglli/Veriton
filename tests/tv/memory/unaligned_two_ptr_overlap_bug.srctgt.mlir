// Unsound: two unconstrained !tt.ptr<i32> pointers may partially overlap by 2 bytes
// (e.g., %q = %p + 2), so assuming %p != %q implies no aliasing is a bug.
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %a: i32, %b: i32) -> i32 {
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %iq = tt.ptr_to_int %q : !tt.ptr<i32> -> i64
    %neq = arith.cmpi ne, %ip, %iq : i64
    llvm.intr.assume %neq : i1
    tt.store %p, %a : !tt.ptr<i32>
    tt.store %q, %b : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %a: i32, %b: i32) -> i32 {
    %ip = tt.ptr_to_int %p : !tt.ptr<i32> -> i64
    %iq = tt.ptr_to_int %q : !tt.ptr<i32> -> i64
    %neq = arith.cmpi ne, %ip, %iq : i64
    llvm.intr.assume %neq : i1
    tt.store %p, %a : !tt.ptr<i32>
    tt.store %q, %b : !tt.ptr<i32>
    tt.return %a : i32
  }
}
