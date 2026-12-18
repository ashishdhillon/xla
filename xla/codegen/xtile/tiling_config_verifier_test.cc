/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/codegen/xtile/tiling_config_verifier.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/proto/parse_text_proto.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using TilingConfigVerifierTest = HloHardwareIndependentTestBase;

constexpr absl::string_view kNegate = R"hlo(
  ENTRY main {
    p = f32[8,16] parameter(0)
    ROOT n = f32[8,16] negate(p)
  }
)hlo";

TEST_F(TilingConfigVerifierTest, AcceptsRootAndParameterTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
  config.mutable_anchors(0)->set_instruction("param.0");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
}

TEST_F(TilingConfigVerifierTest, ChecksParallelSizesAgainstSelectedOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[8,16] parameter(0)
      q = f32[8] parameter(1)
      ROOT t = (f32[8,16], f32[8]) tuple(p, q)
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root@1" parallel: 4 }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
  config.mutable_anchors(0)->add_parallel(8);
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("root@1: expected 1")));
}

TEST_F(TilingConfigVerifierTest, RejectsNonPositiveSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 0 ]
    }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dimension 1")));
  config.mutable_anchors(0)->set_parallel(1, -2);
  EXPECT_THAT(
      TilingConfigVerifier::Verify(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("dimension 1")));
}

TEST_F(TilingConfigVerifierTest, RequiresExactlyOneSizingAnchor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  const HloComputation& fusion = *module->entry_computation();
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, TilingConfig()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
    anchors {
      instruction: "param.0"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
}

TEST_F(TilingConfigVerifierTest, ChecksLoopOnlyReferences) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8,16] parameter(0)
      zero = f32[] constant(0)
      a = f32[8] reduce(p, zero), dimensions={1}, to_apply=sum
      b = f32[8] reduce(p, zero), dimensions={1}, to_apply=sum
      ROOT result = f32[8] add(a, b)
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" parallel: 4 }
    anchors { instruction: "reduce.0" sequential: 8 }
    anchors { instruction: "reduce.1" sequential: 8 }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
  TilingConfig sequential_only = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "reduce.0" sequential: 8 }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, sequential_only),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
  config.mutable_anchors(2)->set_instruction("reduce");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("reduce")));
  config.mutable_anchors(2)->set_instruction("reduce.2");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("reduce.2")));
}

TEST_F(TilingConfigVerifierTest, ScalarReductionNeedsOnlySequentialSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[] reduce(p, zero), dimensions={0}, to_apply=sum
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" sequential: 4 }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
  TilingConfig two_anchors = config;
  TilingConfig::Anchor* second = two_anchors.add_anchors();
  second->set_instruction("constant");
  second->add_sequential(4);
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, two_anchors),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
  config.mutable_anchors(0)->set_instruction("constant");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
  config.mutable_anchors(0)->set_instruction("root");
  config.mutable_anchors(0)->clear_sequential();
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("sequential")));
}

TEST_F(TilingConfigVerifierTest, SequentialSizesBelongToTheInstruction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      z = f32[] parameter(2)
      w = f32[] parameter(3)
      a = f32[] add(x, z)
      b = f32[] add(y, w)
      ROOT pair = (f32[], f32[]) tuple(a, b)
    }
    ENTRY main {
      p = f32[8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = (f32[8], f32[8]) reduce(p, p, zero, zero),
          dimensions={1}, to_apply=sum
    }
  )hlo"));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root@0" parallel: 4 sequential: 8 }
    anchors { instruction: "reduce@1" sequential: 8 }
  )pb");
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("multiple sequential")));
  config.mutable_anchors(0)->clear_sequential();
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
}

TEST_F(TilingConfigVerifierTest, RejectsNonPositiveSequentialSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> scalar_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[] reduce(p, zero), dimensions={0}, to_apply=sum
    }
  )hlo"));
  const HloComputation& scalar_fusion = *scalar_module->entry_computation();
  TilingConfig scalar_config = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "root" sequential: 0 }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(scalar_fusion, scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 0")));
  scalar_config.mutable_anchors(0)->set_sequential(0, -4);
  EXPECT_THAT(
      TilingConfigVerifier::Verify(scalar_fusion, scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 0")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> non_scalar_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[4,8,16] parameter(0)
      zero = f32[] constant(0)
      ROOT r = f32[4] reduce(p, zero), dimensions={1,2}, to_apply=sum
    }
  )hlo"));
  const HloComputation& non_scalar_fusion =
      *non_scalar_module->entry_computation();
  TilingConfig non_scalar_config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: 2
      sequential: [ 4, 0 ]
    }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(non_scalar_fusion, non_scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 1")));
  non_scalar_config.mutable_anchors(0)->set_sequential(1, -2);
  EXPECT_THAT(
      TilingConfigVerifier::Verify(non_scalar_fusion, non_scalar_config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("loop 1")));
}

TEST_F(TilingConfigVerifierTest, RequiresAllGatherTilePerOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      ag = (f32[8,16], f32[4]) all-gather(p, q),
          dimensions={0}, replica_groups={{0,1}}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = f32[4] get-tuple-element(ag), index=1
      ROOT t = (f32[8,16], f32[4]) tuple(gte0, gte1)
    }
  )hlo",
                                                    /*replica_count=*/2));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
  config.mutable_anchors(1)->set_instruction("param.1");
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-root instruction")));
  *config.mutable_anchors(1) = config.anchors(0);
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate output 0")));
  config.mutable_anchors()->RemoveLast();
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("per collective root output")));
}

TEST_F(TilingConfigVerifierTest, AcceptsReduceScatterTilePerOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[8,16] parameter(0)
      q = f32[4] parameter(1)
      rs = (f32[4,16], f32[2]) reduce-scatter(p, q),
          dimensions={0}, replica_groups={{0,1}}, to_apply=sum
      gte0 = f32[4,16] get-tuple-element(rs), index=0
      gte1 = f32[2] get-tuple-element(rs), index=1
      ROOT t = (f32[4,16], f32[2]) tuple(gte0, gte1)
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, AcceptsSingleOutputAllGather) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      ROOT ag = f32[8,16] all-gather(p), dimensions={0}, replica_groups={{0,1}}
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(*module->entry_computation(), config));
}

TEST_F(TilingConfigVerifierTest, RejectsBareVariadicAllGatherRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      ROOT ag = (f32[8,16], f32[4]) all-gather(p, q),
          dimensions={0}, replica_groups={{0,1}}
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(*module->entry_computation(), config),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("get-tuple-element")));
}

TEST_F(TilingConfigVerifierTest,
       RejectsLoneScalarReduceInVariadicCollectiveFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    sum {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      zero = f32[] constant(0)
      r = f32[] reduce(q, zero), dimensions={0}, to_apply=sum
      b = f32[2] broadcast(r), dimensions={}
      q2 = f32[2] add(q, b)
      ag = (f32[8,16], f32[4]) all-gather(p, q2),
          dimensions={0}, replica_groups={{0,1}}
      gte0 = f32[8,16] get-tuple-element(ag), index=0
      gte1 = f32[4] get-tuple-element(ag), index=1
      ROOT t = (f32[8,16], f32[4]) tuple(gte0, gte1)
    }
  )hlo",
                                                    /*replica_count=*/2));
  const HloComputation& fusion = *module->entry_computation();
  TilingConfig lone_reduce = ParseTextProtoOrDie(R"pb(
    anchors { instruction: "reduce" sequential: 2 }
  )pb");
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, lone_reduce),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("per collective root output")));

  TilingConfig with_root_tiles = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
    anchors { instruction: "root@1" parallel: 2 }
    anchors { instruction: "reduce" sequential: 2 }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, with_root_tiles));
}

TEST_F(TilingConfigVerifierTest, RejectsMixedFormatsButNotLegacyConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kNegate));
  const HloComputation& fusion = *module->entry_computation();
  BlockLevelFusionConfig config = ParseTextProtoOrDie(R"pb(
    output_tiles { sizes: [ 4, 8 ] }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
  *config.mutable_tiling() = ParseTextProtoOrDie<TilingConfig>(R"pb(
    anchors {
      instruction: "root"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(
      TilingConfigVerifier::Verify(fusion, config),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("output_tiles")));
  config.clear_output_tiles();
  config.add_sequential_tile_sizes(8);
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("sequential_tile_sizes")));
  config.clear_sequential_tile_sizes();
  config.set_num_tiles_per_pid(2);
  EXPECT_THAT(TilingConfigVerifier::Verify(fusion, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("num_tiles_per_pid")));
  config.clear_num_tiles_per_pid();
  EXPECT_OK(TilingConfigVerifier::Verify(fusion, config));
}

TEST_F(TilingConfigVerifierTest,
       IgnoresDeadInstructionsAndControlDependencies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    ENTRY main {
      p = f32[4,16] parameter(0)
      q = f32[2] parameter(1)
      dead_ag = (f32[8,16], f32[4]) all-gather(p, q),
          dimensions={0}, replica_groups={{0,1}}
      n = f32[4,16] negate(p)
      m = f32[2] negate(q), control-predecessors={n}
      ROOT t = (f32[4,16], f32[2]) tuple(n, m)
    }
  )hlo",
                                                    /*replica_count=*/2));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      parallel: [ 4, 8 ]
    }
  )pb");
  EXPECT_OK(TilingConfigVerifier::Verify(*module->entry_computation(), config));
}

}  // namespace
}  // namespace xla::xtile
