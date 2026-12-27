// Verify tt.histogram on i1 -> 4 bins produces zero for bins >= 2 in both SMT
// and Eval.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=[1,1,1,1] %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func @src(%x: tensor<4xi1>) -> tensor<4xi32> {
    %h = tt.histogram %x : tensor<4xi1> -> tensor<4xi32>
    tt.return %h : tensor<4xi32>
  }
  tt.func @tgt(%x: tensor<4xi1>) -> tensor<4xi32> {
    %h = tt.histogram %x : tensor<4xi1> -> tensor<4xi32>
    %idx = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %lt = arith.cmpi slt, %idx, %c2 : tensor<4xi32>
    %r = arith.select %lt, %h, %c0 : tensor<4xi1>, tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
