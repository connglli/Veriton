// Upstream Triton compiler pass test: test/Triton/inline-hints.mlir (chunk 0)
// Verifies --passes=inline,canonicalize preserves semantics (9 functions verified).
// PASSES: inline,canonicalize
// TEST-ARGS: --unroll=4
tt.func private @get_ptrs(%ptr: tensor<128x!tt.ptr<f32>>, %offsets: tensor<128xi32>) -> tensor<128x!tt.ptr<f32>> {
  %0 = tt.addptr %ptr, %offsets : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  tt.return %0 : tensor<128x!tt.ptr<f32>>
}

tt.func public @caller(%arg0: tensor<128x!tt.ptr<f32>>, %arg1: tensor<128xi32>) -> tensor<128x!tt.ptr<f32>> {
  %0 = tt.call @get_ptrs(%arg0, %arg1) {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<16> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>} : (tensor<128x!tt.ptr<f32>>, tensor<128xi32>) -> tensor<128x!tt.ptr<f32>>
  tt.return %0 : tensor<128x!tt.ptr<f32>>
}

tt.func private @get_offsets(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0 = arith.addi %arg, %arg : tensor<128xi32>
  %1 = arith.muli %arg, %arg {tt.contiguity = dense<2> : tensor<1xi32>} : tensor<128xi32>
  tt.return %0, %1 : tensor<128xi32>, tensor<128xi32>
}

tt.func public @first_result(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0:2 = tt.call @get_offsets(%arg) : (tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  %a = tt.annotate %0#0 {tt.constancy = dense<1> : tensor<1xi32>, tt.contiguity = dense<16> : tensor<1xi32>, tt.divisibility = dense<32> : tensor<1xi32>} : tensor<128xi32>
  tt.return %a, %0#1 : tensor<128xi32>, tensor<128xi32>
}

tt.func public @second_result(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0:2 = tt.call @get_offsets(%arg) : (tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  %b = tt.annotate %0#1 {tt.constancy = dense<4> : tensor<1xi32>, tt.contiguity = dense<8> : tensor<1xi32>, tt.divisibility = dense<16> : tensor<1xi32>} : tensor<128xi32>
  tt.return %0#0, %b : tensor<128xi32>, tensor<128xi32>
}

tt.func private @pass_through(%a: tensor<128xi32>, %b: tensor<8x16xi32>) -> (tensor<8x16xi32>, tensor<128xi32>) {
  tt.return %b, %a : tensor<8x16xi32>, tensor<128xi32>
}

tt.func public @pass_through_caller(%a: tensor<128xi32> {tt.divisibility = dense<32> : tensor<1xi32>}, %b: tensor<8x16xi32>) -> (tensor<8x16xi32>, tensor<128xi32>) {
  %0:2 = tt.call @pass_through(%a, %b) : (tensor<128xi32>, tensor<8x16xi32>) -> (tensor<8x16xi32>, tensor<128xi32>)
  %x = tt.annotate %0#0 {tt.contiguity = dense<[1, 8]> : tensor<2xi32>} : tensor<8x16xi32>
  %y = tt.annotate %0#1 {tt.contiguity = dense<16> : tensor<1xi32>} : tensor<128xi32>
  tt.return %x, %y : tensor<8x16xi32>, tensor<128xi32>
}

tt.func private @split(%arg: tensor<128x2xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0, %1 = tt.split %arg : tensor<128x2xi32> -> tensor<128xi32>
  tt.return %1, %0 : tensor<128xi32>, tensor<128xi32>
}

tt.func public @split_caller(%arg: tensor<128x2xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0:2 = tt.call @split(%arg) : (tensor<128x2xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  %x = tt.annotate %0#0 {tt.contiguity = dense<16> : tensor<1xi32>} : tensor<128xi32>
  tt.return %x, %0#1 : tensor<128xi32>, tensor<128xi32>
}

tt.func private @nested(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0:2 = tt.call @get_offsets(%arg) : (tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  tt.return %0#1, %0#0 : tensor<128xi32>, tensor<128xi32>
}

tt.func public @nested_caller(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0:2 = tt.call @nested(%arg) : (tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  %x = tt.annotate %0#0 {tt.contiguity = dense<8> : tensor<1xi32>} : tensor<128xi32>
  %y = tt.annotate %0#1 {tt.divisibility = dense<32> : tensor<1xi32>} : tensor<128xi32>
  tt.return %x, %y : tensor<128xi32>, tensor<128xi32>
}

tt.func private @duplicate(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  tt.return %arg, %arg : tensor<128xi32>, tensor<128xi32>
}

tt.func public @duplicate_caller(%arg: tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>) {
  %0:2 = tt.call @duplicate(%arg) : (tensor<128xi32>) -> (tensor<128xi32>, tensor<128xi32>)
  %x = tt.annotate %0#0 {tt.contiguity = dense<8> : tensor<1xi32>} : tensor<128xi32>
  %y = tt.annotate %0#1 {tt.contiguity = dense<16> : tensor<1xi32>} : tensor<128xi32>
  tt.return %x, %y : tensor<128xi32>, tensor<128xi32>
}

tt.func private @single_split(%arg: tensor<128x2xi32>) -> tensor<128xi32> {
  %0, %1 = tt.split %arg : tensor<128x2xi32> -> tensor<128xi32>
  tt.return %1 : tensor<128xi32>
}

tt.func public @single_split_caller(%arg: tensor<128x2xi32>) -> tensor<128xi32> {
  %0 = tt.call @single_split(%arg) {tt.contiguity = dense<16> : tensor<1xi32>} : (tensor<128x2xi32>) -> tensor<128xi32>
  tt.return %0 : tensor<128xi32>
}

tt.func private @identity(%arg: tensor<128xi32>) -> tensor<128xi32> {
  tt.return %arg : tensor<128xi32>
}

tt.func public @identity_caller(%arg: tensor<128xi32>) -> tensor<128xi32> {
  %0 = tt.call @identity(%arg) {tt.contiguity = dense<16> : tensor<1xi32>} : (tensor<128xi32>) -> tensor<128xi32>
  tt.return %0 : tensor<128xi32>
}
