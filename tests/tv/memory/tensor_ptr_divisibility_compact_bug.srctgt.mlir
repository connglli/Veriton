// Verify array-typed tt.divisibility on pointer tensors widens ptrBits instead
// of causing vacuous UNSAT under compact 12-bit pointers.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func @src(%p: tensor<4x!tt.ptr<i32>> {tt.divisibility = dense<4096> : tensor<1xi32>}) -> tensor<4xi32> {
    %v = tt.load %p : tensor<4x!tt.ptr<i32>>
    tt.return %v : tensor<4xi32>
  }
  tt.func @tgt(%p: tensor<4x!tt.ptr<i32>> {tt.divisibility = dense<4096> : tensor<1xi32>}) -> tensor<4xi32> {
    %c999 = arith.constant dense<999> : tensor<4xi32>
    tt.return %c999 : tensor<4xi32>
  }
}
