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

#ifndef XLA_PJRT_C_PJRT_C_API_EXECUTION_GRAPH_EXTENSION_H_
#define XLA_PJRT_C_PJRT_C_API_EXECUTION_GRAPH_EXTENSION_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "xla/pjrt/c/pjrt_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// This extension is optional and experimental; its ABI may break at any time.
//
// PJRT extension for capturing, validating, patching, and replaying
// device-resident execution graphs composed of pre-compiled
// PJRT_LoadedExecutable and host-to-device copy nodes bound to PJRT_Buffer
// slots.
//
// Lifetime, memory, and concurrency contracts:
// - Every `PJRT_ExecutionGraphBuilder` and `PJRT_ExecutionGraph` must be
//   destroyed before the `PJRT_Client` that created it.
// - `PJRT_ExecutionGraphBuilder` is not thread-safe; callers must synchronize
//   concurrent mutations during capture.
// - `PJRT_ExecutionGraph` is thread-safe: concurrent calls to `execute` and
//   `update_node_buffers` serialize internally. Updates order after all
//   previously submitted `execute` calls on that graph and before all
//   subsequently submitted `execute` calls.
// - `PJRT_LoadedExecutable*` handles may be destroyed after `builder_build`
//   succeeds; the built graph retains the underlying device programs.
// - External (boundary) `PJRT_Buffer*` handles (`is_internal_* == false`) must
//   outlive the `PJRT_ExecutionGraph` or remain alive until patched out via
//   `update_node_buffers` and its `update_done_event` completes. Internal
//   scratch `PJRT_Buffer*` wrappers (`is_internal_* == true`) may be destroyed
//   after `builder_build` succeeds, as the graph retains their device memory.
// - HBM compaction: bound `PJRT_Buffer` allocations remain unpinned; backends
//   that compact or relocate device memory must track and refresh relocated
//   buffer addresses before executing or patching the graph.
// - In-place output definition events: backends implementing in-place writes
//   must synchronously replace the definition event of every external output
//   `PJRT_Buffer*` written by a replay (including executable outputs, copy
//   destinations, and patched slots) before `execute` returns, so subsequent
//   PJRT operations on those buffers (e.g., `ToHostBuffer`, `CopyToDevice`,
//   `CopyToRemoteDevice`, or executable launches) order after the replay
//   without waiting on `done_event` on the host.

#define PJRT_API_EXECUTION_GRAPH_EXTENSION_VERSION 1

typedef struct PJRT_ExecutionGraphBuilder PJRT_ExecutionGraphBuilder;
typedef struct PJRT_ExecutionGraph PJRT_ExecutionGraph;

// Queries whether `executable` can execute inside a resident execution graph
// node without per-launch host rendezvous (false if it uses host transfers,
// host executions, debug/output callbacks, multi-slice host coordination, or
// unaliased buffer donors).
struct PJRT_ExecutionGraph_IsExecutableSupported_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;
  PJRT_LoadedExecutable* executable;
  bool is_supported;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_IsExecutableSupported_Args,
                          is_supported);

typedef PJRT_Error* PJRT_ExecutionGraph_IsExecutableSupported(
    PJRT_ExecutionGraph_IsExecutableSupported_Args* args);

// Creates a graph builder bound to a single addressable `device`. Queue 0 is
// pre-created.
struct PJRT_ExecutionGraph_Builder_Create_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;
  PJRT_Device* device;
  PJRT_ExecutionGraphBuilder* builder;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_Create_Args, builder);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_Create(
    PJRT_ExecutionGraph_Builder_Create_Args* args);

// Frees `builder`. `builder` may be nullptr. Must always be called to free a
// builder created by `builder_create`, regardless of whether `builder_build`
// succeeded, failed, or was never called.
struct PJRT_ExecutionGraph_Builder_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_Destroy_Args, builder);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_Destroy(
    PJRT_ExecutionGraph_Builder_Destroy_Args* args);

// Allocates an additional virtual execution queue within `builder`. Every
// non-zero queue that contains nodes must causally fork from queue 0 and join
// back into queue 0 via sync events before completion.
struct PJRT_ExecutionGraph_Builder_CreateQueue_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_CreateQueue_Args,
                          queue_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_CreateQueue(
    PJRT_ExecutionGraph_Builder_CreateQueue_Args* args);

// Allocates a symbolic synchronization event for cross-queue fork/join
// dependencies. Each sync event must be signaled exactly once via
// `builder_record_sync_event` and waited on at least once via
// `builder_wait_sync_event`.
struct PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t sync_event_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args,
                          sync_event_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_CreateSyncEvent(
    PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args* args);

// Records `sync_event_id` at the current tail of `queue_id`.
struct PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  uint32_t sync_event_id;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args,
                          sync_event_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_RecordSyncEvent(
    PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args* args);

// Enqueues a wait on `sync_event_id` onto `queue_id`.
struct PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  uint32_t sync_event_id;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args,
                          sync_event_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_WaitSyncEvent(
    PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args* args);

// Appends an executable launch node onto `queue_id` with bound input and output
// `PJRT_Buffer` slots.
struct PJRT_ExecutionGraph_Builder_AddExecutableNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  PJRT_LoadedExecutable* executable;
  PJRT_Buffer* const* inputs;
  size_t num_inputs;
  PJRT_Buffer* const* outputs;
  size_t num_outputs;
  // Optional `[num_inputs]` flags (may be nullptr). When true, slot `i` is
  // produced exclusively inside the graph and never read/written externally,
  // allowing the runtime to skip per-replay PJRT buffer lock acquisition.
  const bool* is_internal_input;
  // Optional `[num_outputs]` flags (may be nullptr). When true, slot `o` is
  // consumed exclusively inside the graph and never observed externally,
  // allowing the runtime to skip per-replay PJRT buffer lock acquisition.
  const bool* is_internal_output;
  uint32_t node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_AddExecutableNode_Args,
                          node_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_AddExecutableNode(
    PJRT_ExecutionGraph_Builder_AddExecutableNode_Args* args);

// Appends an asynchronous host-to-device copy node onto `queue_id` that reads
// `src_host_ptr` anew on each replay (using `dst_buffer`'s element type,
// logical dimensions, and compact major-to-minor host layout), linearizes it
// into device layout, and writes `dst_buffer` in place. Caller must keep
// `src_host_ptr` valid and immutable during each `execute` until completion
// (e.g., pinned host memory).
struct PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  const void* src_host_ptr;
  PJRT_Buffer* dst_buffer;
  bool is_internal_output;
  uint32_t node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(
    PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args, node_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode(
    PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args* args);

// Validates the graph DAG, eagerly preloads all referenced executables on
// device, and materializes the executable graph. Does not free `builder`; the
// caller must still call `builder_destroy` whether build succeeds or fails, and
// a builder cannot be built or mutated again after `builder_build` is called.
// Asynchronous device staging orders before any subsequent `execute` or
// `update_node_buffers` call and surfaces staging failures on those calls.
// Caller owns `graph`.
struct PJRT_ExecutionGraph_Builder_Build_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  PJRT_ExecutionGraph* graph;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_Build_Args, graph);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_Build(
    PJRT_ExecutionGraph_Builder_Build_Args* args);

// Describes a single in-place external buffer slot replacement on an existing
// node (`is_internal_*` scratch slots cannot be patched).
struct PJRT_ExecutionGraph_BufferPatch {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  uint32_t node_id;
  bool is_output;
  size_t slot_index;
  PJRT_Buffer* new_buffer;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_BufferPatch, new_buffer);

// Describes a single host source pointer replacement on an existing
// host-to-device copy node.
struct PJRT_ExecutionGraph_HostPointerPatch {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  uint32_t node_id;
  const void* new_host_ptr;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_HostPointerPatch, new_host_ptr);

// Validates and patches one or more external input/output buffer slots and/or
// host copy source pointers without rebuilding the graph. Array elements are
// strided by `patches[0].struct_size` and `host_patches[0].struct_size` for
// forward ABI compatibility. Updates order after all previously submitted
// `execute` calls on `graph` and before all subsequent `execute` calls (without
// requiring the caller to host-wait on `update_done_event` before calling
// `execute`, though old replaced `PJRT_Buffer*` handles must remain alive until
// `update_done_event` completes). Caller owns `update_done_event`.
struct PJRT_ExecutionGraph_UpdateNodeBuffers_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraph* graph;
  const PJRT_ExecutionGraph_BufferPatch* patches;
  size_t num_patches;
  const PJRT_ExecutionGraph_HostPointerPatch* host_patches;
  size_t num_host_patches;
  PJRT_Event* update_done_event;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_UpdateNodeBuffers_Args,
                          update_done_event);

typedef PJRT_Error* PJRT_ExecutionGraph_UpdateNodeBuffers(
    PJRT_ExecutionGraph_UpdateNodeBuffers_Args* args);

// Replays `graph` once on its bound device after build staging, prior
// replays/updates on `graph`, and boundary input definition events complete,
// synchronously updating each overwritten external output buffer's definition
// event before returning. Caller owns `done_event`.
struct PJRT_ExecutionGraph_Execute_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraph* graph;
  PJRT_Event* done_event;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Execute_Args, done_event);

typedef PJRT_Error* PJRT_ExecutionGraph_Execute(
    PJRT_ExecutionGraph_Execute_Args* args);

// Frees `graph`. `graph` may be nullptr. Any in-flight executions continue to
// hold underlying program and buffer references until device completion.
struct PJRT_ExecutionGraph_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraph* graph;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Destroy_Args, graph);

typedef PJRT_Error* PJRT_ExecutionGraph_Destroy(
    PJRT_ExecutionGraph_Destroy_Args* args);

typedef struct PJRT_ExecutionGraph_Extension {
  PJRT_Extension_Base base;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_IsExecutableSupported*
      is_executable_supported;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_Create* builder_create;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_Destroy* builder_destroy;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_CreateQueue* builder_create_queue;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_CreateSyncEvent*
      builder_create_sync_event;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_RecordSyncEvent*
      builder_record_sync_event;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_WaitSyncEvent*
      builder_wait_sync_event;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_AddExecutableNode*
      builder_add_executable_node;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode*
      builder_add_host_to_device_copy_node;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_Build* builder_build;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_UpdateNodeBuffers* update_node_buffers;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Execute* execute;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Destroy* destroy;
} PJRT_ExecutionGraph_Extension;
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Extension, destroy);

#ifdef __cplusplus
}
#endif

#endif  // XLA_PJRT_C_PJRT_C_API_EXECUTION_GRAPH_EXTENSION_H_
