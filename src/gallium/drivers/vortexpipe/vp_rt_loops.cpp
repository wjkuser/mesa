/* SPDX-License-Identifier: MIT */
#include "vp_nir_to_llvm.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Transforms/Utils/LCSSA.h"
#include "llvm/Transforms/Utils/LoopPeel.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"

using namespace llvm;

extern "C" bool
vp_rt_flags_have_mask(LLVMModuleRef module, LLVMValueRef flags, uint32_t mask)
{
   KnownBits known = computeKnownBits(unwrap(flags), unwrap(module)->getDataLayout());
   return (known.One.getZExtValue() & mask) == mask;
}

/* Keep statically known flag values visible through the control-input
 * capture. Only dynamic fields need instructions at initialization. */
extern "C" void
vp_specialize_query_flags(LLVMValueRef capture)
{
   auto *call = dyn_cast<CallInst>(unwrap(capture));
   if (!call || !call->isInlineAsm())
      return;
   /* Applications build flags through sequences of conditional ORs.
    * Traverse the selection DAG once, including chains deeper than
    * value tracking's recursion limit. */
   const auto &dl = call->getModule()->getDataLayout();
   SmallVector<Value *, 8> work{call->getArgOperand(0)};
   SmallPtrSet<Value *, 16> seen;
   uint32_t mask = 0;
   while (!work.empty()) {
      Value *v = work.pop_back_val();
      if (!seen.insert(v).second)
         continue;
      if (auto *sel = dyn_cast<SelectInst>(v)) {
         work.push_back(sel->getTrueValue());
         work.push_back(sel->getFalseValue());
      } else if (auto *op = dyn_cast<BinaryOperator>(v);
                 op && op->getOpcode() == Instruction::Or) {
         work.push_back(op->getOperand(0));
         work.push_back(op->getOperand(1));
      } else {
         mask |= computeKnownBits(v, dl).getMaxValue().getZExtValue();
         if (mask == UINT32_MAX)
            return;
      }
   }
   IRBuilder<> b(call->getNextNode());
   Value *masked = b.CreateAnd(call, mask);
   call->replaceUsesWithIf(masked, [masked](Use &use) { return use.getUser() != masked; });
}

/* nir_lower_shader_calls selects the resume body on loop entry and the
 * ordinary shader body on subsequent iterations. The native continuation
 * jumps directly into the appropriate path. */
static bool
has_entry_selector(const Loop *loop)
{
   auto *branch = dyn_cast<BranchInst>(loop->getHeader()->getTerminator());
   if (!branch || !branch->isConditional())
      return false;
   auto *flag = dyn_cast<PHINode>(branch->getCondition());
   if (!flag || flag->getParent() != loop->getHeader() ||
       flag->getNumIncomingValues() != 2)
      return false;
   auto *a = dyn_cast<ConstantInt>(flag->getIncomingValue(0));
   auto *b = dyn_cast<ConstantInt>(flag->getIncomingValue(1));
   return a && b && a != b &&
          loop->contains(flag->getIncomingBlock(0)) !=
          loop->contains(flag->getIncomingBlock(1));
}

static bool
has_separate_bodies(Loop *loop, const DominatorTree &dom)
{
   auto *branch = cast<BranchInst>(loop->getHeader()->getTerminator());
   for (BasicBlock *block : loop->blocks()) {
      if (block->hasAddressTaken())
         return false;
      bool first = dom.dominates(branch->getSuccessor(0), block);
      bool second = dom.dominates(branch->getSuccessor(1), block);
      for (Instruction &inst : *block) {
         if (auto *call = dyn_cast<CallBase>(&inst))
            if (call->cannotDuplicate())
               return false;
         /* Only one copy of either body can execute. Computation, clocks
          * and subgroup operations shared by both paths must stay joined. */
         if (first == second && !isa<PHINode, BranchInst>(&inst))
            return false;
      }
   }
   return true;
}

/* Follow the local producer chain of an address or branch predicate. Loads
 * that already execute before a split may overlap, even when the texture
 * instruction itself runs in just one of the successor masks. */
static void
local_loads(Value *root, BasicBlock &block, SmallPtrSetImpl<LoadInst *> &loads)
{
   SmallVector<Value *, 16> work{root};
   SmallPtrSet<Value *, 16> visited;
   while (!work.empty()) {
      auto *inst = dyn_cast<Instruction>(work.pop_back_val());
      if (!inst || inst->getParent() != &block || !visited.insert(inst).second)
         continue;
      if (auto *load = dyn_cast<LoadInst>(inst)) {
         if (load->isSimple() && !load->getPointerAddressSpace())
            loads.insert(load);
         continue;
      }
      if (isa<PHINode, CallBase>(inst))
         continue;
      for (Value *input : inst->operands())
         work.push_back(input);
   }
}

/* Keep the launch of coordinate loads independent of the descriptor
 * decision. A compiler memory clobber preserves their original control
 * dependence through IR and machine sinking. It emits no GPU instruction,
 * waits for no load, and introduces no speculative memory accesses. */
static void
preserve_texture_loads(Function &kernel)
{
   for (BasicBlock &block : kernel) {
      auto *br = dyn_cast<BranchInst>(block.getTerminator());
      if (!br || !br->isConditional())
         continue;
      SmallPtrSet<LoadInst *, 4> predicate;
      local_loads(br->getCondition(), block, predicate);
      if (predicate.empty())
         continue;
      SmallPtrSet<LoadInst *, 8> coords;
      for (auto *edge : successors(&block)) {
         if (edge->getSinglePredecessor() != &block)
            continue;
         for (auto &i : *edge) {
            auto *tex = dyn_cast<CallInst>(&i);
            if (!tex || !tex->isInlineAsm())
               continue;
            auto *code = cast<InlineAsm>(tex->getCalledOperand());
            if (!StringRef(code->getAsmString()).starts_with("vx_tex_lz ") || tex->arg_size() != 3)
               continue;
            for (unsigned arg : {1u, 2u}) {
               auto *coord = tex->getArgOperand(arg);
               if (auto *cast = dyn_cast<BitCastInst>(coord))
                  coord = cast->getOperand(0);
               local_loads(coord, block, coords);
            }
         }
      }
      if (llvm::none_of(coords, [&](LoadInst *l) { return !predicate.contains(l); }))
         continue;
      IRBuilder<> b(br);
      auto *type = FunctionType::get(b.getVoidTy(), false);
      b.CreateCall(InlineAsm::get(type, "", "~{memory}", true));
   }
}

/* Keep independent continuation reloads together on the loop back edge.
 * Native traces issue the next ray's coordinates alongside the counter
 * reload, before testing the new depth. Sinking them through the loop
 * header creates another dependent load round on every surviving ray.
 * Only constrain the compiler. Never hoist memory ops or widen a mask. */
static bool
uses_frame_word(Value *value, const Loop &loop, Value *frame)
{
   SmallVector<Value *, 16> work{value};
   SmallPtrSet<Instruction *, 16> visited;
   while (!work.empty()) {
      auto *i = dyn_cast<Instruction>(work.pop_back_val());
      if (!i || !loop.contains(i) || !visited.insert(i).second)
         continue;
      if (auto *load = dyn_cast<LoadInst>(i)) {
         if (!load->isSimple() || load->getPointerAddressSpace())
            continue;
         int64_t offset;
         auto *base = GetPointerBaseWithConstantOffset(
            load->getPointerOperand(), offset, i->getDataLayout());
         auto *address = dyn_cast<IntToPtrInst>(base);
         if (address && address->getOperand(0) == frame)
            return true;
         continue;
      }
      if (isa<PHINode, CallBase>(i))
         continue;
      for (Value *arg : i->operands())
         work.push_back(arg);
   }
   return false;
}

static void
preserve_resume_loads(Loop *loop, Value *frame)
{
   auto *br = dyn_cast<BranchInst>(loop->getHeader()->getTerminator());
   auto *back = loop->getLoopLatch();
   if (!back || !br || !br->isConditional() || !loop->isLoopExiting(loop->getHeader()))
      return;
   auto *cmp = dyn_cast<ICmpInst>(br->getCondition());
   if (!cmp)
      return;
   bool counter = false, data = false;
   for (PHINode &phi : loop->getHeader()->phis()) {
      bool tested = cmp->getOperand(0) == &phi || cmp->getOperand(1) == &phi;
      if ((tested ? counter : data) || !uses_frame_word(phi.getIncomingValueForBlock(back), *loop, frame))
         continue;
      if (tested)
         counter = true;
      else
         data = true;
   }
   if (counter && data) {
      IRBuilder<> b(back->getTerminator());
      auto *type = FunctionType::get(b.getVoidTy(), false);
      b.CreateCall(InlineAsm::get(type, "", "~{memory}", true));
   }
}

extern "C" void
vp_lower_rt_resume_loops(LLVMModuleRef module, LLVMValueRef frame)
{
   Function *kernel = unwrap(module)->getFunction("kernel_main");
   if (!kernel || kernel->isDeclaration())
      return;
   preserve_texture_loads(*kernel);
   LoopAnalysisManager loops;
   FunctionAnalysisManager functions;
   CGSCCAnalysisManager sccs;
   ModuleAnalysisManager modules;
   PassBuilder passes;
   passes.registerModuleAnalyses(modules);
   passes.registerCGSCCAnalyses(sccs);
   passes.registerFunctionAnalyses(functions);
   passes.registerLoopAnalyses(loops);
   passes.crossRegisterProxies(loops, functions, sccs, modules);

   auto initial = functions.getResult<LoopAnalysis>(*kernel).getLoopsInPreorder();
   if (frame)
      for (Loop *loop : initial)
         preserve_resume_loads(loop, unwrap(frame));
   if (llvm::none_of(initial, has_entry_selector))
      return;
   FunctionPassManager canonicalize;
   canonicalize.addPass(LoopSimplifyPass());
   canonicalize.addPass(LCSSAPass());
   canonicalize.run(*kernel, functions);

   auto &info = functions.getResult<LoopAnalysis>(*kernel);
   auto &dom = functions.getResult<DominatorTreeAnalysis>(*kernel);
   auto &evolution = functions.getResult<ScalarEvolutionAnalysis>(*kernel);
   auto &assumptions = functions.getResult<AssumptionAnalysis>(*kernel);
   auto ordered = info.getLoopsInPreorder();
   for (Loop *loop : llvm::reverse(ordered)) {
      if (has_entry_selector(loop) && canPeel(loop) &&
          !getLoopConvergenceHeart(loop) && has_separate_bodies(loop, dom)) {
         ValueToValueMapTy map;
         peelLoop(loop, 1, &info, &evolution, dom, &assumptions, true, map);
      }
   }
}
