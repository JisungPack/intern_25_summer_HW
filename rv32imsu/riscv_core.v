//-----------------------------------------------------------------
//                         RISC-V Core
//                            V0.9.7
//                     Ultra-Embedded.com
//                     Copyright 2014-2019
//
//                   admin@ultra-embedded.com
//
//                       License: BSD
//-----------------------------------------------------------------
//
// Copyright (c) 2014-2019, Ultra-Embedded.com
// All rights reserved.
// 
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions 
// are met:
//   - Redistributions of source code must retain the above copyright
//     notice, this list of conditions and the following disclaimer.
//   - Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer 
//     in the documentation and/or other materials provided with the 
//     distribution.
//   - Neither the name of the author nor the names of its contributors 
//     may be used to endorse or promote products derived from this 
//     software without specific prior written permission.
// 
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS 
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT 
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR 
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE AUTHOR BE 
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR 
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF 
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR 
// BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF 
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF 
// THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF 
// SUCH DAMAGE.
//-----------------------------------------------------------------

module riscv_core
(
    // Inputs
     input           clk_i
    ,input           rst_i
    ,input  [ 31:0]  mem_d_data_rd_i        // mmu_arb
    ,input           mem_d_accept_i         // mmu_arb
    ,input           mem_d_ack_i            // mmu_arb
    ,input           mem_d_error_i          // mmu_arb
    ,input  [ 10:0]  mem_d_resp_tag_i       // mmu_arb

    ,input           mem_i_accept_i         // mmu
    ,input           mem_i_valid_i          // mmu
    ,input           mem_i_error_i          // mmu
    ,input  [ 31:0]  mem_i_inst_i           // mmu

    ,input           intr_i                 // csr
    ,input  [ 31:0]  reset_vector_i         // csr
    ,input  [ 31:0]  cpu_id_i               // csr

    // Outputs
    ,output [ 31:0]  mem_d_addr_o           // mmu_arb
    ,output [ 31:0]  mem_d_data_wr_o        // mmu_arb
    ,output          mem_d_rd_o             // mmu_arb
    ,output [  3:0]  mem_d_wr_o             // mmu_arb
    ,output          mem_d_cacheable_o      // mmu_arb
    ,output [ 10:0]  mem_d_req_tag_o        // mmu_arb
    ,output          mem_d_invalidate_o     // mmu_arb
    ,output          mem_d_flush_o          // mmu_arb

    ,output          mem_i_rd_o             // mmu
    ,output          mem_i_flush_o          // mmu
    ,output          mem_i_invalidate_o     // mmu
    ,output [ 31:0]  mem_i_pc_o             // mmu
);

wire           mmu_flush_w;                 // mmu <- csr
wire           csr_stall_w;                 // decode <- csr
wire           fetch_accept_w;              // fetch <- decode
wire  [ 57:0]  opcode_instr_w;              // exec, lsu, csr, muldiv <- decode
wire           arb_mmu_error_w;             // mmu <- mmu_arb
wire           csr_opcode_valid_w;          // csr <- decode
wire           arb_mmu_accept_w;            // mmu <- mmu_arb
wire           branch_csr_request_w;        // decode <- csr
wire  [ 31:0]  mmu_ifetch_inst_w;           // fetch <- mmu
wire  [ 31:0]  opcode_pc_w;                 // exec, lsu, csr, muldiv <- decode
wire           mmu_lsu_error_w;             // lsu <- mmu
wire           writeback_csr_squash_w;      // decode <- csr
wire           arb_cpu_cacheable_w;         // mmu_arb <- mmu
wire  [ 31:0]  mmu_fault_addr_w;            // lsu <- mmu
wire           arb_cpu_error_w;             // mmi <- mmu_arb
wire           fault_store_w;               // csr <- lsu
wire           mmu_fetch_fault_w;           // fetch <- mmu
wire           mmu_ifetch_valid_w;          // fetch <- mmu
wire           arb_cpu_rd_w;                // mmu_arb <- mmu
wire  [ 31:0]  arb_mmu_data_wr_w;           // mmu_arb <- mmu
wire           writeback_exec_squash_w;     // decode <- exec
wire  [ 10:0]  arb_mmu_req_tag_w;           // mmu <- mmu_arb
wire           fault_misaligned_load_w;     // csr <- lsu
wire  [ 31:0]  writeback_muldiv_value_w;    // decode <- muldiv
wire  [  3:0]  mmu_lsu_wr_w;                // mmu <- lsu
wire           branch_request_w;            // csr, decode <- exec
wire           mmu_ifetch_flush_w;          // mmu <- fetch
wire           fetch_invalidate_w;          // fetch <- decode
wire           exec_stall_w;                // decode <- exec
wire  [ 31:0]  mmu_lsu_data_wr_w;           // mmu <- lsu
wire  [ 10:0]  mmu_lsu_resp_tag_w;          // lsu <- mmu
wire  [ 10:0]  mmu_lsu_req_tag_w;           // mmu <- lsu
wire  [ 31:0]  opcode_ra_operand_w;         // exec, lsu, csr, muldiv <- decode
wire           muldiv_opcode_valid_w;       // muldiv <- decode
wire  [  4:0]  writeback_exec_idx_w;        // decode <- exec
wire           arb_mmu_cacheable_w;         // mmu_arb <- mmu
wire           fault_page_store_w;          // csr <- lsu
wire  [ 31:0]  branch_pc_w;                 // csr, decode <- exec
wire           muldiv_stall_w;              // decode <- muldiv
wire           lsu_stall_w;                 // decode <- lsu
wire  [  4:0]  writeback_csr_idx_w;         // decode <- csr
wire  [ 31:0]  arb_cpu_data_rd_w;           // mmu <- mmu_arb
wire  [ 31:0]  opcode_opcode_w;             // exec, lsu, csr, muldiv <- decode
wire  [  4:0]  opcode_rb_idx_w;             // exec, lsu, csr, muldiv <- decode
wire           fetch_branch_w;              // fetch <- decode
wire  [ 31:0]  mmu_ifetch_pc_w;             // mmu <- fetch
wire           arb_cpu_flush_w;             // mmu_arb <- mmu
wire  [  4:0]  writeback_mem_idx_w;         // decode <- lsu
wire           arb_mmu_rd_w;                // mmu_arb <- mmu
wire  [ 10:0]  arb_cpu_req_tag_w;           // mmu_arb <- mmu
wire  [ 31:0]  arb_mmu_data_rd_w;           // mmu <- mmu_arb
wire           arb_mmu_ack_w;               // mmu <- mmu_arb
wire           mmu_lsu_accept_w;            // lsu <- mmu
wire  [ 31:0]  mmu_lsu_addr_w;              // mmu <- lsu
wire  [ 31:0]  fault_addr_w;                // csr <- lsu
wire           mmu_ifetch_accept_w;         // fetch <- mmu
wire           mmu_lsu_ack_w;               // lsu <- mmu
wire  [ 31:0]  fetch_pc_w;                  // decode <- fetch
wire           fault_load_w;                // csr <- lsu
wire           mmu_ifetch_invalidate_w;     // mmu <- fetch
wire  [  4:0]  writeback_muldiv_idx_w;      // decode <- muldiv
wire           fault_misaligned_store_w;    // csr <- lsu
wire  [ 31:0]  arb_cpu_addr_w;              // mmu_arb <- mmu
wire           mmu_lsu_rd_w;                // mmu <- lsu
wire           mmu_ifetch_error_w;          // fetch <- mmu
wire           mmu_supervisor_w;            // mmu <- csr
wire           arb_cpu_ack_w;               // mmu <- mmu_arb
wire           arb_cpu_invalidate_w;        // mmu_arb <- mmu
wire  [ 31:0]  arb_mmu_addr_w;              // mmu_arb <- mmu
wire  [  4:0]  opcode_ra_idx_w;             // exec, lsu, csr, muldiv <- decode
wire  [ 31:0]  writeback_mem_value_w;       // decode <- lsu
wire  [  3:0]  arb_cpu_wr_w;                // mmu_arb <- mmu
wire           mmu_ifetch_rd_w;             // mmu <- fetch
wire  [ 31:0]  branch_csr_pc_w;             // decode <- csr
wire  [ 10:0]  arb_cpu_resp_tag_w;          // mmu <- mmu_arb
wire           arb_cpu_accept_w;            // mmu <- mmu_arb
wire           mmu_load_fault_w;            // lsu <- mmu
wire  [ 31:0]  mmu_satp_w;                  // mmu <- csr
wire  [ 31:0]  opcode_rb_operand_w;         // exec, lsu, csr, muldiv <- decode
wire           mmu_lsu_invalidate_w;        // mmu <- lsu
wire           fault_page_load_w;           // csr <- lsu
wire  [ 31:0]  arb_cpu_data_wr_w;           // mmu_arb <- mmu
wire  [  4:0]  opcode_rd_idx_w;             // exec, lsu, csr, muldiv <- decode
wire           fetch_valid_w;               // decode <- fetch
wire           mmu_lsu_cacheable_w;         // mmu <- lsu
wire  [  3:0]  arb_mmu_wr_w;                // mmu_arb <- mmu
wire           lsu_opcode_valid_w;          // lsu <- decode
wire  [ 31:0]  fetch_instr_w;               // decode <- fetch
wire           arb_mmu_invalidate_w;        // mmu_arb <- mmu
wire  [ 31:0]  mmu_lsu_data_rd_w;           // lsu <- mmu
wire           exec_opcode_valid_w;         // exec <- decode
wire           mmu_lsu_flush_w;             // mmu <- lsu
wire  [ 31:0]  fetch_branch_pc_w;           // fetch <- decode
wire           writeback_muldiv_squash_w;   // decode <- muldiv
wire           mmu_sum_w;                   // mmu <- csr
wire  [ 31:0]  writeback_exec_value_w;      // decode <- exec
wire  [ 10:0]  arb_mmu_resp_tag_w;          // mmu <- mmu_arb 
wire  [ 31:0]  writeback_csr_value_w;       // decode <- csr
wire           writeback_mem_squash_w;      // decode <- lsu
wire           mmu_store_fault_w;           // lsu <- mmu
wire           arb_mmu_flush_w;             // mmu_arb <- mmu

// minstret
wire           instruction_valid_w;

// mhpm
wire           icache_stall_w;
wire           scoreboard_stall_w;

// BP
wire  [31:0]   bp_pred_pc_w;
wire  [31:0]   branch_source_w;

wire  [31:0]   de_pred_pc_w;

wire           bp_branch_is_taken_w;
wire           bp_branch_is_not_taken_w;
wire           bp_branch_is_call_w;
wire           bp_branch_is_ret_w;
wire           bp_branch_is_jmp_w;


wire           btb_hit_w;
wire           btb_miss_w;

riscv_exec u_exec
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.opcode_valid_i(exec_opcode_valid_w)               // exec <- decode      
    ,.opcode_instr_i(opcode_instr_w)                    // exec, lsu, csr, muldiv <- decode
    ,.opcode_opcode_i(opcode_opcode_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_pc_i(opcode_pc_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_rd_idx_i(opcode_rd_idx_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_idx_i(opcode_ra_idx_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_idx_i(opcode_rb_idx_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_operand_i(opcode_ra_operand_w)          // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_operand_i(opcode_rb_operand_w)          // exec, lsu, csr, muldiv <- decode

    // BP
    ,.exec_pred_pc_i(de_pred_pc_w)                      // decode <- exec

    // Outputs
    ,.branch_request_o(branch_request_w)                // csr, decode <- exec
    ,.branch_pc_o(branch_pc_w)                          // csr, decode <- exec
    ,.writeback_idx_o(writeback_exec_idx_w)             // decode <- exec
    ,.writeback_squash_o(writeback_exec_squash_w)       // decode <- exec
    ,.writeback_value_o(writeback_exec_value_w)         // decode <- exec
    ,.stall_o(exec_stall_w)                             // decode <- exec

    // BP
    ,.branch_source_o(branch_source_w)                  // bp <- exec
    ,.branch_is_taken_o(bp_branch_is_taken_w)           // bp <- exec
    ,.branch_is_not_taken_o(bp_branch_is_not_taken_w)   // bp <- exec
    ,.branch_is_call_o(bp_branch_is_call_w)             // bp <- exec
    ,.branch_is_ret_o(bp_branch_is_ret_w)               // bp <- exec
    ,.branch_is_jmp_o(bp_branch_is_jmp_w)               // bp <- exec

);

riscv_mmu u_mmu
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.outport_data_rd_i(arb_mmu_data_rd_w)              // mmu <- mmu_arb
    ,.outport_accept_i(arb_mmu_accept_w)                // mmu <- mmu_arb
    ,.outport_ack_i(arb_mmu_ack_w)                      // mmu <- mmu_arb
    ,.outport_error_i(arb_mmu_error_w)                  // mmu <- mmu_arb
    ,.outport_resp_tag_i(arb_mmu_resp_tag_w)            // mmu <- mmu_arb
    ,.supervisor_i(mmu_supervisor_w)                    // mmu <- csr
    ,.sum_i(mmu_sum_w)                                  // mmu <- csr
    ,.flush_i(mmu_flush_w)                              // mmu <- csr
    ,.satp_i(mmu_satp_w)                                // mmu <- csr
    ,.fetch_in_rd_i(mmu_ifetch_rd_w)                    // mmu <- fetch
    ,.fetch_in_flush_i(mmu_ifetch_flush_w)              // mmu <- fetch
    ,.fetch_in_invalidate_i(mmu_ifetch_invalidate_w)    // mmu <- fetch
    ,.fetch_in_pc_i(mmu_ifetch_pc_w)                    // mmu <- fetch
    ,.fetch_out_accept_i(mem_i_accept_i)                // mmu
    ,.fetch_out_valid_i(mem_i_valid_i)                  // mmu
    ,.fetch_out_error_i(mem_i_error_i)                  // mmu
    ,.fetch_out_inst_i(mem_i_inst_i)                    // mmu
    ,.lsu_in_addr_i(mmu_lsu_addr_w)                     // mmu <- lsu
    ,.lsu_in_data_wr_i(mmu_lsu_data_wr_w)               // mmu <- lsu
    ,.lsu_in_rd_i(mmu_lsu_rd_w)                         // mmu <- lsu
    ,.lsu_in_wr_i(mmu_lsu_wr_w)                         // mmu <- lsu
    ,.lsu_in_cacheable_i(mmu_lsu_cacheable_w)           // mmu <- lsu
    ,.lsu_in_req_tag_i(mmu_lsu_req_tag_w)               // mmu <- lsu
    ,.lsu_in_invalidate_i(mmu_lsu_invalidate_w)         // mmu <- lsu
    ,.lsu_in_flush_i(mmu_lsu_flush_w)                   // mmu <- lsu
    ,.lsu_out_data_rd_i(arb_cpu_data_rd_w)              // mmu <- mmu_arb
    ,.lsu_out_accept_i(arb_cpu_accept_w)                // mmu <- mmu_arb
    ,.lsu_out_ack_i(arb_cpu_ack_w)                      // mmu <- mmu_arb
    ,.lsu_out_error_i(arb_cpu_error_w)                  // mmu <- mmu_arb
    ,.lsu_out_resp_tag_i(arb_cpu_resp_tag_w)            // mmu <- mmu_arb

    // Outputs
    ,.outport_addr_o(arb_mmu_addr_w)                    // mmu_arb <- mmu
    ,.outport_data_wr_o(arb_mmu_data_wr_w)              // mmu_arb <- mmu
    ,.outport_rd_o(arb_mmu_rd_w)                        // mmu_arb <- mmu
    ,.outport_wr_o(arb_mmu_wr_w)                        // mmu_arb <- mmu
    ,.outport_cacheable_o(arb_mmu_cacheable_w)          // mmu_arb <- mmu
    ,.outport_req_tag_o(arb_mmu_req_tag_w)              // mmu_arb <- mmu
    ,.outport_invalidate_o(arb_mmu_invalidate_w)        // mmu_arb <- mmu
    ,.outport_flush_o(arb_mmu_flush_w)                  // mmu_arb <- mmu
    ,.fetch_in_accept_o(mmu_ifetch_accept_w)            // fetch <- mmu
    ,.fetch_in_valid_o(mmu_ifetch_valid_w)              // fetch <- mmu
    ,.fetch_in_error_o(mmu_ifetch_error_w)              // fetch <- mmu
    ,.fetch_in_inst_o(mmu_ifetch_inst_w)                // fetch <- mmu
    ,.fetch_out_rd_o(mem_i_rd_o)                        // mmu
    ,.fetch_out_flush_o(mem_i_flush_o)                  // mmu
    ,.fetch_out_invalidate_o(mem_i_invalidate_o)        // mmu
    ,.fetch_out_pc_o(mem_i_pc_o)                        // mmu
    ,.fetch_fault_o(mmu_fetch_fault_w)                  // fetch <- mmu
    ,.fetch_fault_addr_o()                              // 
    ,.lsu_in_data_rd_o(mmu_lsu_data_rd_w)               // lsu <- mmu
    ,.lsu_in_accept_o(mmu_lsu_accept_w)                 // lsu <- mmu
    ,.lsu_in_ack_o(mmu_lsu_ack_w)                       // lsu <- mmu
    ,.lsu_in_error_o(mmu_lsu_error_w)                   // lsu <- mmu
    ,.lsu_in_resp_tag_o(mmu_lsu_resp_tag_w)             // lsu <- mmu
    ,.lsu_out_addr_o(arb_cpu_addr_w)                    // mmu_arb <- mmu
    ,.lsu_out_data_wr_o(arb_cpu_data_wr_w)              // mmu_arb <- mmu
    ,.lsu_out_rd_o(arb_cpu_rd_w)                        // mmu_arb <- mmu
    ,.lsu_out_wr_o(arb_cpu_wr_w)                        // mmu_arb <- mmu
    ,.lsu_out_cacheable_o(arb_cpu_cacheable_w)          // mmu_arb <- mmu
    ,.lsu_out_req_tag_o(arb_cpu_req_tag_w)              // mmu_arb <- mmu
    ,.lsu_out_invalidate_o(arb_cpu_invalidate_w)        // mmu_arb <- mmu
    ,.lsu_out_flush_o(arb_cpu_flush_w)                  // mmu_arb <- mmu
    ,.load_fault_o(mmu_load_fault_w)                    // lsu <- mmu
    ,.store_fault_o(mmu_store_fault_w)                  // lsu <- mmu
    ,.fault_addr_o(mmu_fault_addr_w)                    // lsu <- mmu
);

riscv_mmu_arb u_arb
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.inport_cpu_addr_i(arb_cpu_addr_w)                 // mmu_arb <- mmu
    ,.inport_cpu_data_wr_i(arb_cpu_data_wr_w)           // mmu_arb <- mmu
    ,.inport_cpu_rd_i(arb_cpu_rd_w)                     // mmu_arb <- mmu
    ,.inport_cpu_wr_i(arb_cpu_wr_w)                     // mmu_arb <- mmu
    ,.inport_cpu_cacheable_i(arb_cpu_cacheable_w)       // mmu_arb <- mmu
    ,.inport_cpu_req_tag_i(arb_cpu_req_tag_w)           // mmu_arb <- mmu
    ,.inport_cpu_invalidate_i(arb_cpu_invalidate_w)     // mmu_arb <- mmu
    ,.inport_cpu_flush_i(arb_cpu_flush_w)               // mmu_arb <- mmu
    ,.inport_mmu_addr_i(arb_mmu_addr_w)                 // mmu_arb <- mmu
    ,.inport_mmu_data_wr_i(arb_mmu_data_wr_w)           // mmu_arb <- mmu
    ,.inport_mmu_rd_i(arb_mmu_rd_w)                     // mmu_arb <- mmu
    ,.inport_mmu_wr_i(arb_mmu_wr_w)                     // mmu_arb <- mmu
    ,.inport_mmu_cacheable_i(arb_mmu_cacheable_w)       // mmu_arb <- mmu
    ,.inport_mmu_req_tag_i(arb_mmu_req_tag_w)           // mmu_arb <- mmu
    ,.inport_mmu_invalidate_i(arb_mmu_invalidate_w)     // mmu_arb <- mmu
    ,.inport_mmu_flush_i(arb_mmu_flush_w)               // mmu_arb <- mmu
    ,.outport_data_rd_i(mem_d_data_rd_i)                // mmu_arb
    ,.outport_accept_i(mem_d_accept_i)                  // mmu_arb
    ,.outport_ack_i(mem_d_ack_i)                        // mmu_arb
    ,.outport_error_i(mem_d_error_i)                    // mmu_arb
    ,.outport_resp_tag_i(mem_d_resp_tag_i)              // mmu_arb

    // Outputs
    ,.inport_cpu_data_rd_o(arb_cpu_data_rd_w)           // mmu <- mmu_arb
    ,.inport_cpu_accept_o(arb_cpu_accept_w)             // mmu <- mmu_arb
    ,.inport_cpu_ack_o(arb_cpu_ack_w)                   // mmu <- mmu_arb
    ,.inport_cpu_error_o(arb_cpu_error_w)               // mmu <- mmu_arb
    ,.inport_cpu_resp_tag_o(arb_cpu_resp_tag_w)         // mmu <- mmu_arb
    ,.inport_mmu_data_rd_o(arb_mmu_data_rd_w)           // mmu <- mmu_arb
    ,.inport_mmu_accept_o(arb_mmu_accept_w)             // mmu <- mmu_arb
    ,.inport_mmu_ack_o(arb_mmu_ack_w)                   // mmu <- mmu_arb
    ,.inport_mmu_error_o(arb_mmu_error_w)               // mmu <- mmu_arb
    ,.inport_mmu_resp_tag_o(arb_mmu_resp_tag_w)         // mmu <- mmu_arb
    ,.outport_addr_o(mem_d_addr_o)                      // mmu_arb
    ,.outport_data_wr_o(mem_d_data_wr_o)                // mmu_arb
    ,.outport_rd_o(mem_d_rd_o)                          // mmu_arb                            
    ,.outport_wr_o(mem_d_wr_o)                          // mmu_arb
    ,.outport_cacheable_o(mem_d_cacheable_o)            // mmu_arb                
    ,.outport_req_tag_o(mem_d_req_tag_o)                // mmu_arb            
    ,.outport_invalidate_o(mem_d_invalidate_o)          // mmu_arb                
    ,.outport_flush_o(mem_d_flush_o)                    // mmu_arb        
);

riscv_lsu u_lsu
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.opcode_valid_i(lsu_opcode_valid_w)                        // lsu <- decode
    ,.opcode_instr_i(opcode_instr_w)                            // exec, lsu, csr, muldiv <- decode
    ,.opcode_opcode_i(opcode_opcode_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_pc_i(opcode_pc_w)                                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rd_idx_i(opcode_rd_idx_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_idx_i(opcode_ra_idx_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_idx_i(opcode_rb_idx_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_operand_i(opcode_ra_operand_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_operand_i(opcode_rb_operand_w)                  // exec, lsu, csr, muldiv <- decode
    ,.mem_data_rd_i(mmu_lsu_data_rd_w)                          // lsu <- mmu
    ,.mem_accept_i(mmu_lsu_accept_w)                            // lsu <- mmu
    ,.mem_ack_i(mmu_lsu_ack_w)                                  // lsu <- mmu
    ,.mem_error_i(mmu_lsu_error_w)                              // lsu <- mmu
    ,.mem_resp_tag_i(mmu_lsu_resp_tag_w)                        // lsu <- mmu
    ,.mmu_load_fault_i(mmu_load_fault_w)                        // lsu <- mmu
    ,.mmu_store_fault_i(mmu_store_fault_w)                      // lsu <- mmu
    ,.mmu_fault_addr_i(mmu_fault_addr_w)                        // lsu <- mmu

    // Outputs
    ,.mem_addr_o(mmu_lsu_addr_w)                                // mmu <- lsu
    ,.mem_data_wr_o(mmu_lsu_data_wr_w)                          // mmu <- lsu
    ,.mem_rd_o(mmu_lsu_rd_w)                                    // mmu <- lsu
    ,.mem_wr_o(mmu_lsu_wr_w)                                    // mmu <- lsu
    ,.mem_cacheable_o(mmu_lsu_cacheable_w)                      // mmu <- lsu
    ,.mem_req_tag_o(mmu_lsu_req_tag_w)                          // mmu <- lsu
    ,.mem_invalidate_o(mmu_lsu_invalidate_w)                    // mmu <- lsu
    ,.mem_flush_o(mmu_lsu_flush_w)                              // mmu <- lsu
    ,.writeback_idx_o(writeback_mem_idx_w)                      // decode <- lsu
    ,.writeback_squash_o(writeback_mem_squash_w)                // decode <- lsu
    ,.writeback_value_o(writeback_mem_value_w)                  // decode <- lsu
    ,.fault_store_o(fault_store_w)                              // csr <- lsu
    ,.fault_load_o(fault_load_w)                                // csr <- lsu
    ,.fault_misaligned_store_o(fault_misaligned_store_w)        // csr <- lsu
    ,.fault_misaligned_load_o(fault_misaligned_load_w)          // csr <- lsu
    ,.fault_page_store_o(fault_page_store_w)                    // csr <- lsu
    ,.fault_page_load_o(fault_page_load_w)                      // csr <- lsu
    ,.fault_addr_o(fault_addr_w)                                // csr <- lsu
    ,.stall_o(lsu_stall_w)                                      // decode, csr <- lsu
);

riscv_csr u_csr
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.intr_i(intr_i)                                            // csr

                                                                // minstret
    ,.instruction_valid_i(instruction_valid_w)                  // csr <- decode
    
                                                                // mhpm                                                         
    ,.lsu_stall_i(lsu_stall_w)                                  // csr <- lsu
    ,.muldiv_stall_i(muldiv_stall_w)                            // csr <- fetch
    ,.scoreboard_stall_i(scoreboard_stall_w)                    // csr <- decode

    ,.opcode_valid_i(csr_opcode_valid_w)                        // csr <- decode
    ,.opcode_instr_i(opcode_instr_w)                            // exec, lsu, csr, muldiv <- decode                                    
    ,.opcode_opcode_i(opcode_opcode_w)                          // exec, lsu, csr, muldiv <- decode        
    ,.opcode_pc_i(opcode_pc_w)                                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rd_idx_i(opcode_rd_idx_w)                          // exec, lsu, csr, muldiv <- decode        
    ,.opcode_ra_idx_i(opcode_ra_idx_w)                          // exec, lsu, csr, muldiv <- decode        
    ,.opcode_rb_idx_i(opcode_rb_idx_w)                          // exec, lsu, csr, muldiv <- decode        
    ,.opcode_ra_operand_i(opcode_ra_operand_w)                  // exec, lsu, csr, muldiv <- decode                
    ,.opcode_rb_operand_i(opcode_rb_operand_w)                  // exec, lsu, csr, muldiv <- decode                
    ,.branch_exec_request_i(branch_request_w)                   // csr, decode <- exec
    ,.branch_exec_pc_i(branch_pc_w)                             // csr, decode <- exec
    ,.cpu_id_i(cpu_id_i)                                        // csr
    ,.reset_vector_i(reset_vector_i)                            // csr
    ,.fault_store_i(fault_store_w)                              // csr <- lsu
    ,.fault_load_i(fault_load_w)                                // csr <- lsu
    ,.fault_misaligned_store_i(fault_misaligned_store_w)        // csr <- lsu
    ,.fault_misaligned_load_i(fault_misaligned_load_w)          // csr <- lsu
    ,.fault_page_store_i(fault_page_store_w)                    // csr <- lsu
    ,.fault_page_load_i(fault_page_load_w)                      // csr <- lsu
    ,.fault_addr_i(fault_addr_w)                                // csr <- lsu

    // BP
    ,.btb_hit_i(btb_hit_w)                                       // csr <- bp
    ,.btb_miss_i(btb_miss_w)                                     // csr <- bp

    ,.branch_is_taken_i(bp_branch_is_taken_w)                    // exec <- bp
    ,.branch_is_not_taken_i(bp_branch_is_not_taken_w)            // exec <- bp

    // Outputs
    ,.writeback_idx_o(writeback_csr_idx_w)                      // decode <- csr
    ,.writeback_squash_o(writeback_csr_squash_w)                // decode <- csr
    ,.writeback_value_o(writeback_csr_value_w)                  // decode <- csr
    ,.stall_o(csr_stall_w)                                      // decode <- csr
    ,.branch_csr_request_o(branch_csr_request_w)                // decode <- csr
    ,.branch_csr_pc_o(branch_csr_pc_w)                          // decode <- csr
    ,.mmu_supervisor_o(mmu_supervisor_w)                        // mmu <- csr
    ,.mmu_sum_o(mmu_sum_w)                                      // mmu <- csr
    ,.mmu_flush_o(mmu_flush_w)                                  // mmu <- csr
    ,.mmu_satp_o(mmu_satp_w)                                    // mmu <- csr
);

riscv_muldiv u_muldiv
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.opcode_valid_i(muldiv_opcode_valid_w)             // muldiv <- decode
    ,.opcode_instr_i(opcode_instr_w)                    // exec, lsu, csr, muldiv <- decode
    ,.opcode_opcode_i(opcode_opcode_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_pc_i(opcode_pc_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_rd_idx_i(opcode_rd_idx_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_idx_i(opcode_ra_idx_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_idx_i(opcode_rb_idx_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_operand_i(opcode_ra_operand_w)          // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_operand_i(opcode_rb_operand_w)          // exec, lsu, csr, muldiv <- decode

    // Outputs
    ,.writeback_idx_o(writeback_muldiv_idx_w)           // decode <- muldiv
    ,.writeback_squash_o(writeback_muldiv_squash_w)     // decode <- muldiv
    ,.writeback_value_o(writeback_muldiv_value_w)       // decode <- muldiv
    ,.stall_o(muldiv_stall_w)                           // decode <- muldiv
);

riscv_decode u_decode
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.fetch_valid_i(fetch_valid_w)                              // decode <- fetch
    ,.fetch_instr_i(fetch_instr_w)                              // decode <- fetch
    ,.fetch_pc_i(fetch_pc_w)                                    // decode <- fetch
    ,.branch_request_i(branch_request_w)                        // csr, decode <- exec
    ,.branch_pc_i(branch_pc_w)                                  // csr, decode <- exec
    ,.branch_csr_request_i(branch_csr_request_w)                // decode <- csr
    ,.branch_csr_pc_i(branch_csr_pc_w)                          // decode <- csr
    ,.writeback_exec_idx_i(writeback_exec_idx_w)                // decode <- exec
    ,.writeback_exec_squash_i(writeback_exec_squash_w)          // decode <- exec
    ,.writeback_exec_value_i(writeback_exec_value_w)            // decode <- exec
    ,.writeback_mem_idx_i(writeback_mem_idx_w)                  // decode <- lsu
    ,.writeback_mem_squash_i(writeback_mem_squash_w)            // decode <- lsu
    ,.writeback_mem_value_i(writeback_mem_value_w)              // decode <- lsu
    ,.writeback_csr_idx_i(writeback_csr_idx_w)                  // decode <- csr
    ,.writeback_csr_squash_i(writeback_csr_squash_w)            // decode <- csr
    ,.writeback_csr_value_i(writeback_csr_value_w)              // decode <- csr
    ,.writeback_muldiv_idx_i(writeback_muldiv_idx_w)            // decode <- muldiv
    ,.writeback_muldiv_squash_i(writeback_muldiv_squash_w)      // decode <- muldiv
    ,.writeback_muldiv_value_i(writeback_muldiv_value_w)        // decode <- muldiv
    ,.exec_stall_i(exec_stall_w)                                // decode <- exec 
    ,.lsu_stall_i(lsu_stall_w)                                  // decode <- lsu
    ,.csr_stall_i(csr_stall_w)                                  // decode <- csr
    ,.muldiv_stall_i(muldiv_stall_w)                            // decode <- muldiv

    // BP
    ,.decode_pred_pc_i(mmu_ifetch_pc_w)                         // decode <- fetch
     
    // Outputs
    ,.fetch_branch_o(fetch_branch_w)                            // fetch <- decode  
    ,.fetch_branch_pc_o(fetch_branch_pc_w)                      // fetch <- decode
    ,.fetch_accept_o(fetch_accept_w)                            // fetch <- decode
    ,.exec_opcode_valid_o(exec_opcode_valid_w)                  // exec <- decode
    ,.lsu_opcode_valid_o(lsu_opcode_valid_w)                    // lsu <- decode
    ,.csr_opcode_valid_o(csr_opcode_valid_w)                    // csr <- decode
    ,.muldiv_opcode_valid_o(muldiv_opcode_valid_w)              // muldiv <- decode
    ,.opcode_instr_o(opcode_instr_w)                            // exec, lsu, csr, muldiv <- decode
    ,.opcode_opcode_o(opcode_opcode_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_pc_o(opcode_pc_w)                                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rd_idx_o(opcode_rd_idx_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_idx_o(opcode_ra_idx_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_idx_o(opcode_rb_idx_w)                          // exec, lsu, csr, muldiv <- decode
    ,.opcode_ra_operand_o(opcode_ra_operand_w)                  // exec, lsu, csr, muldiv <- decode
    ,.opcode_rb_operand_o(opcode_rb_operand_w)                  // exec, lsu, csr, muldiv <- decode
    ,.fetch_invalidate_o(fetch_invalidate_w)                    // fetch <- decode

    // minstret
    ,.instruction_valid_o(instruction_valid_w)                  // csr <- decode

    // BP
    ,.decode_pred_pc_o(de_pred_pc_w)                            // exec <- decode

    // mhpm
    ,.scoreboard_stall_o(scoreboard_stall_w)                    // csr <- decode
);  

riscv_fetch u_fetch
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)
    ,.fetch_branch_i(fetch_branch_w)                    // fetch <- decode
    ,.fetch_branch_pc_i(fetch_branch_pc_w)              // fetch <- decode
    ,.fetch_accept_i(fetch_accept_w)                    // fetch <- decode
    ,.icache_accept_i(mmu_ifetch_accept_w)              // fetch <- mmu
    ,.icache_valid_i(mmu_ifetch_valid_w)                // fetch <- mmu
    ,.icache_error_i(mmu_ifetch_error_w)                // fetch <- mmu
    ,.icache_inst_i(mmu_ifetch_inst_w)                  // fetch <- mmu
    ,.mmu_fetch_fault_i(mmu_fetch_fault_w)              // fetch <- mmu
    ,.fetch_invalidate_i(fetch_invalidate_w)            // fetch <- decode

    // BP
    ,.fetch_pred_pc_i(bp_pred_pc_w)                     // fetch <- bp

    // Outputs
    ,.fetch_valid_o(fetch_valid_w)                      // decode <- fetch
    ,.fetch_instr_o(fetch_instr_w)                      // decode <- fetch
    ,.fetch_pc_o(fetch_pc_w)                            // decode <- fetch
    ,.icache_rd_o(mmu_ifetch_rd_w)                      // mmu <- fetch
    ,.icache_flush_o(mmu_ifetch_flush_w)                // mmu <- fetch
    ,.icache_invalidate_o(mmu_ifetch_invalidate_w)      // mmu <- fetch
    ,.icache_pc_o(mmu_ifetch_pc_w)                      // mmu <- fetch
);

riscv_bp u_bp
(
    // Inputs
     .clk_i(clk_i)
    ,.rst_i(rst_i)

    ,.branch_source_i(branch_source_w)                      // bp <- exec
    ,.branch_request_i(branch_request_w)                    // bp <- exec
    ,.branch_pc_i(branch_pc_w)                              // bp <- exec
    ,.branch_is_taken_i(bp_branch_is_taken_w)               // bp <- exec
    ,.branch_is_not_taken_i(bp_branch_is_not_taken_w)       // bp <- exec
    ,.branch_is_call_i(bp_branch_is_call_w)                 // bp <- exec
    ,.branch_is_ret_i(bp_branch_is_ret_w)                   // bp <- exec
    ,.branch_is_jmp_i(bp_branch_is_jmp_w)                   // bp <- exec
    ,.pc_f_i(mmu_ifetch_pc_w)                               // bp <- fetch
    ,.pc_accept_i(~exec_stall_w)                            // bp <- exec

    // Outputs
    ,.bp_pred_pc_o(bp_pred_pc_w)                            // fetch <- bp
    ,.btb_hit_o(btb_hit_w)                                  // csr <- bp
    ,.btb_miss_o(btb_miss_w)                                // csr <- bp
);
endmodule