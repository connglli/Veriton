// Verify compact pointer sizing accounts for pointer-argument tt.contiguity
// spans and wide pointee byte widths so preconditions never become vacuously
// UNSAT on valid 64-bit pointer inputs.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-exec --check-ub --func=src %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB-free"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @src(%%p: tensor<64x!tt.ptr<i4096>> {tt.contiguity = 64 : i32}) -> i32 { %%c0 = arith.constant 0 : i32 tt.return %%c0 : i32 } tt.func @tgt(%%p: tensor<64x!tt.ptr<i4096>> {tt.contiguity = 64 : i32}) -> i32 { %%c1 = arith.constant 1 : i32 tt.return %%c1 : i32 } }" | %veriton-tv -); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func public @src(%p: tensor<16x!tt.ptr<i1024>> {tt.contiguity = 16 : i32}) -> i32 {
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }

  tt.func public @tgt(%p: tensor<16x!tt.ptr<i1024>> {tt.contiguity = 16 : i32}) -> i32 {
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  }
}
