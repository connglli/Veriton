// Upstream Triton AxisInfo pass test: test/Analysis/test-alignment.mlir (chunk 54)
// RUN: %veriton-tv --smt-to=5000 --check-axis-info %s | grep -q "All checked AxisInfo facts are sound!"
tt.func @callee(%arg0: tensor<128x1xi32>) {
  tt.return
}

tt.func @caller() {
  %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %1 = tt.expand_dims %0 {axis = 1: i32} : tensor<128xi32> -> tensor<128x1xi32>
  tt.call @callee(%1) : (tensor<128x1xi32>) -> ()
  tt.return
}
