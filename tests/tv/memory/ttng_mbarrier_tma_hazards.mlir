// Verifies every Hopper mbarrier & TMA hazard/deadlock/UB is caught with exact
// parity by both SMT (veriton-exec) and concrete (veriton-eval) engines.
// RUN: not %veriton-exec --func=missing_wait_raw_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=missing_wait_raw_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=missing_wait_waw_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=missing_wait_waw_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=wait_deadlock_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=wait_deadlock_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=wait_parity1_before_p0_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=wait_parity1_before_p0_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=wait_wrong_parity_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=wait_wrong_parity_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=wait_invalid_parity2_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=wait_invalid_parity2_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tx_under_delivery_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=tx_under_delivery_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tx_over_delivery_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=tx_over_delivery_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=double_init_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=double_init_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=inval_uninit_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=inval_uninit_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=inval_pending_tma_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=inval_pending_tma_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=arrive_underflow_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=arrive_underflow_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=noinc_underflow_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=noinc_underflow_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=clobber_live_mbar_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=clobber_live_mbar_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=dealloc_live_mbar_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=dealloc_live_mbar_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tma_store_smem_war_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=tma_store_smem_war_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tma_store_readonly_global_raw_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=tma_store_readonly_global_raw_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tma_store_pendings1_war_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=tma_store_pendings1_war_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=tma_load_global_war_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=tma_load_global_war_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=inval_incomplete_phase_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=inval_incomplete_phase_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --check-poison --func=inval_poisons_smem %s | grep -q "Return poison: reachable"
// RUN: %veriton-eval --eval --func=inval_poisons_smem %s | grep -q "Return poison: yes"
// RUN: not %veriton-exec --func=init_20bit_overflow_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=init_20bit_overflow_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=cp_async_global_war_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=cp_async_global_war_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=empty_tcgen5_commit_inval_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=empty_tcgen5_commit_inval_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=cp_async_arrive_cta_overflow_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=cp_async_arrive_cta_overflow_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=empty_cp_async_arrive_inval_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=empty_cp_async_arrive_inval_ub %s | grep -q "Outcome: UB"
// RUN: not %veriton-exec --func=dual_barrier_cp_async_inval_ub %s | grep -q "Status: Always UB"
// RUN: not %veriton-eval --eval --func=dual_barrier_cp_async_inval_ub --arg=0=0x10000 %s | grep -q "Outcome: UB"

#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
!desc = !tt.tensordesc<2x4xi32, #shared2>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @missing_wait_raw_ub(%base: !tt.ptr<i32>) -> tensor<2x4xi32, #blocked2> {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %true = arith.constant true
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar, 32, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !desc, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %v = ttg.local_load %buf : !ttg.memdesc<2x4xi32, #shared2, #smem, mutable> -> tensor<2x4xi32, #blocked2>
    tt.return %v : tensor<2x4xi32, #blocked2>
  }

  tt.func public @missing_wait_waw_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %true = arith.constant true
    %z = arith.constant dense<0> : tensor<2x4xi32, #blocked2>
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar, 32, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !desc, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttg.local_store %z, %buf : tensor<2x4xi32, #blocked2> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    tt.return
  }

  tt.func public @wait_deadlock_ub() {
    %c0 = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @wait_parity1_before_p0_ub() {
    %c1 = arith.constant 1 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.wait_barrier %bar, %c1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @wait_wrong_parity_ub() {
    %c1 = arith.constant 1 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.wait_barrier %bar, %c1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @wait_invalid_parity2_ub() {
    %c2 = arith.constant 2 : i32
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.wait_barrier %bar, %c2 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @tx_under_delivery_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %true = arith.constant true
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar, 64, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !desc, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @tx_over_delivery_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %true = arith.constant true
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar, 16, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !desc, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    tt.return
  }

  tt.func public @double_init_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @inval_uninit_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @inval_pending_tma_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %true = arith.constant true
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar, 32, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !desc, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @arrive_underflow_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.arrive_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @noinc_underflow_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // 4 warps * 32 threads = 128 > 1 -> underflow UB
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %bar {noIncrement} : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @clobber_live_mbar_ub() {
    %z = arith.constant dense<0> : tensor<1xi64, #blocked1>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.local_store %z, %bar : tensor<1xi64, #blocked1> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @dealloc_live_mbar_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttg.local_dealloc %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @tma_store_smem_war_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %z = arith.constant dense<1> : tensor<2x4xi32, #blocked2>
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc %z : (tensor<2x4xi32, #blocked2>) -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf : !desc, !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttg.local_store %z, %buf : tensor<2x4xi32, #blocked2> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    tt.return
  }

  tt.func public @tma_store_readonly_global_raw_ub(%base: !tt.ptr<i32>) -> i32 {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %z = arith.constant dense<1> : tensor<2x4xi32, #blocked2>
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc %z : (tensor<2x4xi32, #blocked2>) -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf : !desc, !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    %v = tt.load %base : !tt.ptr<i32>
    tt.return %v : i32
  }

  tt.func public @tma_store_pendings1_war_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %z = arith.constant dense<1> : tensor<2x4xi32, #blocked2>
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf0 = ttg.local_alloc %z : (tensor<2x4xi32, #blocked2>) -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %buf1 = ttg.local_alloc %z : (tensor<2x4xi32, #blocked2>) -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf0 : !desc, !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    ttng.async_tma_copy_local_to_global %desc[%c2, %c0] %buf1 : !desc, !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    // pendings = 1 only drains buf0; buf1 is still in flight!
    ttng.async_tma_store_wait {pendings = 1 : i32}
    ttg.local_store %z, %buf1 : tensor<2x4xi32, #blocked2> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    tt.return
  }

  tt.func public @tma_load_global_war_ub(%base: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %c4_64 = arith.constant 4 : i64
    %c1_64 = arith.constant 1 : i64
    %true = arith.constant true
    %desc = tt.make_tensor_descriptor %base, [%c4, %c4], [%c4_64, %c1_64] : <i32>, !desc
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar, 32, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !desc, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<2x4xi32, #shared2, #smem, mutable>
    // Overwriting global memory read by an unwaited TMA load is a WAR race!
    tt.store %base, %c4 : !tt.ptr<i32>
    ttng.wait_barrier %bar, %c0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @inval_incomplete_phase_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 2 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.arrive_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @inval_poisons_smem() -> tensor<1xi64, #blocked1> {
    %c42 = arith.constant dense<42> : tensor<1xi64, #blocked1>
    %bar = ttg.local_alloc %c42 : (tensor<1xi64, #blocked1>) -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %v = ttg.local_load %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> tensor<1xi64, #blocked1>
    tt.return %v : tensor<1xi64, #blocked1>
  }

  tt.func public @init_20bit_overflow_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // PTX ISA max mbarrier count is 2^20 - 1 = 1048575; 1048576 is UB.
    ttng.init_barrier %bar, 1048576 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @cp_async_global_war_ub(%p: !tt.ptr<i32>) {
    %c7 = arith.constant 7 : i32
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked1>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked1>
    %ptrs = tt.addptr %pb, %off : tensor<4x!tt.ptr<i32>, #blocked1>, tensor<4xi32, #blocked1>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared1, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %buf : tensor<4x!tt.ptr<i32>, #blocked1> -> <4xi32, #shared1, #smem, mutable>
    // Overwriting global memory while cp.async is still in flight is a WAR race!
    tt.store %p, %c7 : !tt.ptr<i32>
    %t1 = ttg.async_commit_group
    %t2 = ttg.async_wait %t1 {num = 0 : i32}
    tt.return
  }

  tt.func public @empty_tcgen5_commit_inval_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.tc_gen5_commit %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // Unwaited async tc_gen5_commit on %bar -> inval_barrier is UB!
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @cp_async_arrive_cta_overflow_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // On a 4-warp (128-thread) CTA, default-mode async_copy_mbarrier_arrive adds up to +128:
    // 1048500 + 128 = 1048628 > 2^20 - 1 (1048575) -> 20-bit counter overflow UB.
    ttng.init_barrier %bar, 1048500 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @empty_cp_async_arrive_inval_ub() {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar, 128 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %bar {noIncrement} : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // Unwaited async cp.async.mbarrier.arrive on %bar -> inval_barrier is UB!
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }

  tt.func public @dual_barrier_cp_async_inval_ub(%p: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %off = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked1>
    %pb = tt.splat %p : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #blocked1>
    %ptrs = tt.addptr %pb, %off : tensor<4x!tt.ptr<i32>, #blocked1>, tensor<4xi32, #blocked1>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<4xi32, #shared1, #smem, mutable>
    %bar0 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %bar1 = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar0, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar1, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %t0 = ttg.async_copy_global_to_local %ptrs, %buf : tensor<4x!tt.ptr<i32>, #blocked1> -> <4xi32, #shared1, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %bar0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.async_copy_mbarrier_arrive %bar1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.arrive_barrier %bar0, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.arrive_barrier %bar1, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // Waiting on %bar0 completes the copy, but %bar1's async arrive is still unwaited!
    ttng.wait_barrier %bar0, %c0 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.inval_barrier %bar1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    tt.return
  }
}
