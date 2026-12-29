// Verify valid-MLIR edge cases never SIGSEGV, SIGABRT, or hit fatal Z3 errors:
// mixed scalar+tensor extern_elementwise, negative async_wait num, non-signless/
// float/i128 hint attrs, 0D/mismatched descriptors, 0D/2D histogram, i0 types,
// and atomic_rmw/atomic_cas mismatched result element types.
// RUN: %veriton-exec --check-ub --check-poison --func=extern_scalar_vec --arg=0=7 --arg=1="[1,2,3,4]" %s | grep -q "Status: UB-free"
// RUN: bash -c 'out=$(%veriton-eval --eval --func=extern_scalar_vec --arg=0=7 --arg=1="[1,2,3,4]" %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Outcome: OK" && echo "$out" | grep -q "Return poison: no"'
// RUN: bash -c 'out=$(%veriton-exec --func=neg_async_wait %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "negative"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=neg_async_wait %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: %veriton-exec --check-ub --check-poison --func=hint_edge_attrs %s | grep -q "Status: UB-free"
// RUN: %veriton-eval --eval --func=hint_edge_attrs %s | grep -q "Outcome: OK"
// RUN: bash -c 'out=$(%veriton-exec --func=desc_0d %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "descriptor"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=desc_0d %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=desc_bad_arity %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "make_tensor_descriptor"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=desc_bad_arity %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=hist_0d %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "histogram"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=hist_0d %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=hist_2d %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "histogram"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=hist_2d %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-tv --check-axis-info %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @i0_cont(%%x: tensor<4xi0> {tt.contiguity = 4 : i32}) { tt.return } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(%veriton-exec --func=i0_cont %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=i0_cont %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=atomic_rmw_bad_ret %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "atomic_rmw"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=atomic_rmw_bad_ret %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=atomic_cas_bad_ret %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "atomic_cas"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=atomic_cas_bad_ret %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=fp4_load %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=fp4_load %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=ptr_i0_gather %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=ptr_i0_gather %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<2x4xi32> {tt.divisibility = 16 : i32}) -> tensor<2x4xi32> { tt.return %%x : tensor<2x4xi32> } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<2x4xi32> {tt.divisibility = 16 : i32}) -> tensor<2x4xi32> { tt.return %%x : tensor<2x4xi32> } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<4xi32> {tt.divisibility = dense<4> : tensor<1xui32>}) -> tensor<4xi32> { tt.return %%x : tensor<4xi32> } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func private @c(%%x: i32 {tt.divisibility = 18446744073709551615 : i128}) -> i32 { tt.return %%x : i32 } tt.func @f(%%x: i32) -> i32 { %%r = tt.call @c(%%x) : (i32) -> i32 tt.return %%r : i32 } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<4xi32>) -> tensor<4xi32> { %%y = arith.addi %%x, %%x {tt.divisibility = dense<4> : tensor<2xi32>} : tensor<4xi32> tt.return %%y : tensor<4xi32> } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<*xf32>) -> tensor<*xf32> { tt.return %%x : tensor<*xf32> } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<*xf32>) -> tensor<*xf32> { tt.return %%x : tensor<*xf32> } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<0xi32>) -> tensor<0x4xi32> { %%y = tt.reshape %%x : tensor<0xi32> -> tensor<0x4xi32> tt.return %%y : tensor<0x4xi32> } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f() -> tensor<?xi32> { %%c = arith.constant 4 : i32 %%y = tt.splat %%c : i32 -> tensor<?xi32> %%z = arith.addi %%y, %%y : tensor<?xi32> tt.return %%z : tensor<?xi32> } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "unsupported"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @f(%%x: tensor<2x4xi32>, %%z: i32) -> i32 { %%y = builtin.unrealized_conversion_cast %%x : tensor<2x4xi32> to i32 %%r = arith.addi %%y, %%z : i32 tt.return %%r : i32 } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=dot_fp_int %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "dot"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=dot_fp_int %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=dot_int_fp %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "dot"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=dot_int_fp %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=dot_i32_i8 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "dot"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=dot_i32_i8 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(%veriton-exec --func=dot_fp8_i32 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "dot"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=dot_fp8_i32 %s); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @src(%%p: !tt.ptr<i8>) -> !tt.ptr<i8> { tt.return %%p : !tt.ptr<i8> } tt.func @tgt(%%p: !tt.ptr<!tt.fp4e2m1x2>) -> !tt.ptr<!tt.fp4e2m1x2> { tt.return %%p : !tt.ptr<!tt.fp4e2m1x2> } }" | %veriton-tv -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "mismatch"'
// RUN: bash -c 'out=$(%veriton-exec --check-ub --func=extern_uf_arity_collision %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Status: UB-free"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @rec(%%x: i32) -> i32 { %%r = tt.call @rec(%%x) : (i32) -> i32 tt.return %%r : i32 } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "cyclic"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @rec(%%x: i32) -> i32 { %%r = tt.call @rec(%%x) : (i32) -> i32 tt.return %%r : i32 } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { tt.func @a(%%x: i32) -> i32 { %%r = tt.call @b(%%x) : (i32) -> i32 tt.return %%r : i32 } tt.func @b(%%x: i32) -> i32 { %%r = tt.call @a(%%x) : (i32) -> i32 tt.return %%r : i32 } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "cyclic"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { llvm.func @ind(%%fp: !llvm.ptr, %%x: i32) -> i32 { %%r = llvm.call %%fp(%%x) : !llvm.ptr, (i32) -> i32 llvm.return %%r : i32 } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "indirect"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { llvm.func @ind(%%fp: !llvm.ptr, %%x: i32) -> i32 { %%r = llvm.call %%fp(%%x) : !llvm.ptr, (i32) -> i32 llvm.return %%r : i32 } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { llvm.func @v(i32, ...) -> i32 llvm.func @caller(%%a: i32, %%b: i32) -> i32 { %%r = llvm.call @v(%%a, %%b) vararg(!llvm.func<i32 (i32, ...)>) : (i32, i32) -> i32 llvm.return %%r : i32 } }" | %veriton-tv --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -qi "variadic"'
// RUN: bash -c 'out=$(printf "%%s\n" "module { llvm.func @v(i32, ...) -> i32 llvm.func @caller(%%a: i32, %%b: i32) -> i32 { %%r = llvm.call @v(%%a, %%b) vararg(!llvm.func<i32 (i32, ...)>) : (i32, i32) -> i32 llvm.return %%r : i32 } }" | %veriton-eval --check-axis-info -); rc=$?; test "$rc" -eq 2 && echo "$out" | grep -q "EVAL_UNSUPPORTED"'
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @extern_scalar_vec(%x: i32, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = tt.extern_elementwise %x, %y {libname = "", libpath = "", pure = true, symbol = "foo"} : (i32, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @neg_async_wait() {
    ttg.async_wait {num = -1 : i32}
    tt.return
  }

  tt.func public @hint_edge_attrs(
      %a: tensor<4xi32> {tt.divisibility = dense<1.0> : tensor<1xf32>},
      %b: tensor<4xi32> {tt.contiguity = 4 : ui32},
      %p: !tt.ptr<i32> {tt.divisibility = 16 : ui32},
      %c: tensor<4xi32> {tt.divisibility = 100000000000000000000 : i128}) -> tensor<4xi32> {
    %s = arith.addi %a, %b : tensor<4xi32>
    %r = arith.addi %s, %c : tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @desc_0d(%d: !tt.tensordesc<f32>) -> tensor<f32> {
    %v = tt.descriptor_load %d[] : !tt.tensordesc<f32> -> tensor<f32>
    tt.return %v : tensor<f32>
  }

  tt.func public @desc_bad_arity(%p: !tt.ptr<f32>, %c: i32) -> tensor<4x4xf32> {
    %d = tt.make_tensor_descriptor %p, [], [] : !tt.ptr<f32>, !tt.tensordesc<4x4xf32>
    %v = tt.descriptor_load %d[%c, %c] : !tt.tensordesc<4x4xf32> -> tensor<4x4xf32>
    tt.return %v : tensor<4x4xf32>
  }

  tt.func public @hist_0d(%x: tensor<4xi32>) -> tensor<i32> {
    %h = tt.histogram %x : tensor<4xi32> -> tensor<i32>
    tt.return %h : tensor<i32>
  }

  tt.func public @hist_2d(%x: tensor<4xi32>, %y: tensor<2x4xi32>) -> tensor<2x4xi32> {
    %h = tt.histogram %x : tensor<4xi32> -> tensor<2x4xi32>
    %z = arith.addi %y, %h : tensor<2x4xi32>
    tt.return %z : tensor<2x4xi32>
  }

  tt.func public @i0_cont(%x: tensor<4xi0> {tt.contiguity = 4 : i32}) {
    tt.return
  }

  tt.func public @atomic_rmw_bad_ret(%p: !tt.ptr<i32>, %v: i32) -> f32 {
    %r = tt.atomic_rmw add, acq_rel, gpu, %p, %v : (!tt.ptr<i32>, i32) -> f32
    %z = arith.addf %r, %r : f32
    tt.return %z : f32
  }

  tt.func public @atomic_cas_bad_ret(%p: !tt.ptr<i32>, %c: i32, %v: i32) -> f32 {
    %r = tt.atomic_cas acq_rel, gpu, %p, %c, %v : (!tt.ptr<i32>, i32, i32) -> f32
    %z = arith.addf %r, %r : f32
    tt.return %z : f32
  }

  tt.func public @fp4_load(%p: !tt.ptr<i8>) -> i8 {
    %p2 = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<!tt.fp4e2m1x2>
    %v = tt.load %p2 : !tt.ptr<!tt.fp4e2m1x2>
    %r = tt.bitcast %v : !tt.fp4e2m1x2 -> i8
    tt.return %r : i8
  }

  tt.func public @ptr_i0_gather(%x: i64, %idx: tensor<4xi32>) -> i64 {
    %p = tt.int_to_ptr %x : i64 -> !tt.ptr<i0>
    %pt = tt.splat %p : !tt.ptr<i0> -> tensor<4x!tt.ptr<i0>>
    %g = tt.gather %pt[%idx] {axis = 0 : i32} : (tensor<4x!tt.ptr<i0>>, tensor<4xi32>) -> tensor<4x!tt.ptr<i0>>
    tt.return %x : i64
  }

  tt.func public @dot_fp_int(%a: tensor<2x2xf16>, %b: tensor<2x2xf16>, %c: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %r = tt.dot %a, %b, %c : tensor<2x2xf16> * tensor<2x2xf16> -> tensor<2x2xi32>
    tt.return %r : tensor<2x2xi32>
  }

  tt.func public @dot_int_fp(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>, %c: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %r = tt.dot %a, %b, %c : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xf32>
    tt.return %r : tensor<2x2xf32>
  }

  tt.func public @dot_i32_i8(%a: tensor<2x2xi32>, %b: tensor<2x2xi32>, %c: tensor<2x2xi8>) -> tensor<2x2xi8> {
    %r = tt.dot %a, %b, %c : tensor<2x2xi32> * tensor<2x2xi32> -> tensor<2x2xi8>
    tt.return %r : tensor<2x2xi8>
  }

  tt.func public @dot_fp8_i32(%a: tensor<2x2xf8E4M3FN>, %b: tensor<2x2xf8E4M3FN>, %c: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %r = tt.dot %a, %b, %c : tensor<2x2xf8E4M3FN> * tensor<2x2xf8E4M3FN> -> tensor<2x2xi32>
    tt.return %r : tensor<2x2xi32>
  }

  tt.func public @extern_uf_arity_collision(%x: i32) -> i32 {
    %a = tt.extern_elementwise %x, %x {libname = "", libpath = "", pure = true, symbol = "f"} : (i32, i32) -> i32
    %b = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "f_2147483751"} : (i32) -> i32
    %c = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "f_2147483753"} : (i32) -> i32
    %d = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "f_2147483754"} : (i32) -> i32
    %e = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, symbol = "f_2147483755"} : (i32) -> i32
    %s1 = arith.addi %a, %b : i32
    %s2 = arith.addi %c, %d : i32
    %s3 = arith.addi %s1, %s2 : i32
    %s4 = arith.addi %s3, %e : i32
    tt.return %s4 : i32
  }
}
