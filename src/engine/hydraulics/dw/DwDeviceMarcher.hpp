// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 Farzan Zeinali
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * @file      DwDeviceMarcher.hpp
 * @brief     Interface between DWSolver and a device Picard loop.
 *
 * @details The classic dynamic wave solver keeps one owner of the model state: DWSolver. A device
 *          backend does not replace that class. It replaces the Picard loop of one execute() and
 *          the Courant step search, and it keeps the routing state on the device between calls:
 *
 *          - static data (geometry, lengths, inverts, tables, the node-to-conduit lists) and the
 *            whole state are uploaded once, by the first call after bind() or after the solver
 *            invalidates the device copy (DwDeviceStep::upload_all);
 *          - after that a call uploads only what the host changed: the lateral inflows, and every
 *            element whose host value differs from the device's, among the arrays the loop reads
 *            before it writes them (the outfall stages and types included);
 *          - execute() downloads, in one transfer, every array of the model state the host can read
 *            (the public NodeData, LinkData and ConduitData arrays the loop writes), so no host
 *            reader of those arrays sees an old value;
 *          - the solver-only arrays stay on the device; pull() brings them back when the host
 *            needs them (a checkpoint, a fallback to the CPU loop, [REPORT] LINK_STEPS).
 *
 *          A model with no other per-step host reader of that state takes the reduced path
 *          (DwDeviceStep::reduced): the device also rolls the state at the step start, sets the
 *          outfall rows the host would set and recomputes the node heads, keeps the per-element
 *          statistics (statistics()), forms the report-time results as float (output()), and
 *          execute() downloads nothing but the divergence count. The node totals (totals()) and
 *          the system sums of the routing mass balance, the final storage and the system outfall
 *          flow (balance()) are formed on the device too, the sums in a fixed tree order, and
 *          only those few numbers come back. Every other host reader asks sync() for the state
 *          first.
 *
 *          The marcher lives in the GPU plugin (src/engine/hydraulics/dw/gpu), so this header
 *          carries no Kokkos and no engine types: plain structs of raw pointers (DwStepArrays.hpp)
 *          that cross the plugin boundary as-is.
 *
 *          Scope (DWSolver::deviceScope checks it, and the CPU solver runs otherwise):
 *          junctions and FREE, NORMAL or FIXED outfalls, conduits of CIRCULAR or RECT_CLOSED
 *          section with one barrel, SURCHARGE_METHOD EXTRAN or SLOT, EXPLICIT node continuity.
 *
 * @see DwStepArrays.hpp, DwKernels.hpp, gpu/KokkosDwMarcher.cpp
 * @ingroup engine_hydraulics
 *
 * @author    Farzan Zeinali
 * @license   Apache-2.0
 */

#ifndef OPENSWMM_ENGINE_DW_DEVICE_MARCHER_HPP
#define OPENSWMM_ENGINE_DW_DEVICE_MARCHER_HPP

#include "DwStepArrays.hpp"

namespace openswmm::dynwave {

/// @name Solver-only array groups that pull() brings back to the host
/// @{
inline constexpr unsigned kDwPullConverged = 1u; ///< node convergence flags (DWNodeArrays)
inline constexpr unsigned kDwPullLinkStep = 2u;  ///< conduit Froude numbers and midpoint areas
inline constexpr unsigned kDwPullRest = 4u;      ///< every other solver-only array
inline constexpr unsigned kDwPullAll = 7u;       ///< all of them
/// @}

/// Sizes of one network for bind(). Only the sizes are read: the marcher allocates its device
/// arrays and copies nothing until the first execute() or courantStep().
struct DwDeviceNetwork {
    step::Arrays host{}; ///< n_nodes, n_conduits, n_csr and the table sizes
};

/// One execute(). Every pointer is read during the call only; none is retained.
struct DwDeviceStep {
    double dt = 0.0;    ///< routing step, s
    int max_trials = 0; ///< Picard iteration limit

    /// True when the host holds the latest state: the static data and every array are uploaded
    /// first. The first call after bind() and the first call after the solver changed its own
    /// arrays on the host must set it.
    bool upload_all = false;

    /// Every array, on the host, sized as in DwDeviceNetwork (DWSolver::deviceArrays). On return
    /// the public state arrays (step::Arrays node depth to normal_flow_limited that NodeData,
    /// LinkData and ConduitData own) hold the step's result.
    step::Arrays host{};

    /// The reduced path: the host has not rolled the state, set the outfall rows or the heads.
    /// The device rolls the old values (NodeData and LinkData save_hyd_state; the old lateral
    /// inflows from its own copy), applies the outfall overflow of Router::initNodeFlows and the
    /// depths of outfall::setAllOutfallDepths, runs the loop and recomputes every head
    /// (Router::updateLinkStates). The public arrays, the old values and the statistics stay on
    /// the device until sync().
    bool reduced = false;

    /// Reduced path only: the host's state arrays were brought up to date (sync()) and may have
    /// been written since. The marcher compares them with what it holds and uploads the changes
    /// before the roll, as on the per-step path. The per-step inputs the host owns (settings,
    /// losses, outfall rows) are compared on every call either way.
    bool compare = false;

    /// The host's statistics arrays: uploaded with upload_all.
    step::Stats stats{};
};

/// One statistics() call: the per-element statistics of one routing step on the device.
struct DwDeviceStats {
    double dt = 0.0;     ///< routing step, s
    double date = 0.0;   ///< the step's end date the maxima are stamped with
    bool update = false; ///< the step is inside the reporting period: update the statistics
};

/// One balance(): the node loop of SWMMEngine::updateRoutingMassBalance on the device, for the
/// step just run, and the system sums. A backflowing outfall's inflow is rewritten there, as on
/// the host, and the outfall exports accumulate there.
struct DwDeviceBalance {
    double dt = 0.0;        ///< routing step, s
    double* sums = nullptr; ///< host buffer of step::kSums doubles to fill, in step::Sum order
};

/// One sync(): bring every public array, the old values and the statistics to the host.
struct DwDeviceSync {
    step::Arrays host{}; ///< host arrays to fill (DWSolver::deviceArrays)
    step::Stats stats{}; ///< host statistics arrays to fill
};

/// Node results output() writes per node (SWMMEngine::postOutputSnapshot), in this order: depth,
/// head, volume, lateral inflow, total inflow, overflow.
inline constexpr int kDwNodeOutputs = 6;
/// Link results output() writes per conduit, in this order: flow, depth, velocity, volume,
/// capacity.
inline constexpr int kDwLinkOutputs = 5;

/// One output(): the node and link results of a report time on the reduced path.
struct DwDeviceOutput {
    double weight = 1.0;       ///< the report instant's weight on the step's end state
    double length = 1.0;       ///< ucf::DisplayUnits::length
    double flow = 1.0;         ///< ucf::DisplayUnits::flow
    double volume = 1.0;       ///< ucf::DisplayUnits::volume
    bool signed_heads = false; ///< SimulationOptions::report_signed_heads
    /// Host buffer for the results in display units as float, field by field: kDwNodeOutputs
    /// blocks of n_nodes, then kDwLinkOutputs blocks of n_conduits. Null: the device updates only
    /// NodeData::stat_max_rpt_depth.
    float* values = nullptr;
};

/// What the Picard loop reports back, mirroring the CPU loop's locals.
struct DwDeviceResult {
    int iterations = 0;     ///< Picard iterations performed
    bool converged = false; ///< the last iteration converged
    unsigned pulled = 0;    ///< solver-only groups (kDwPull*) also brought back to the host
    /// Reduced path: nodes whose head and links whose flow fail SWMMEngine::checkRoutingDiverged's
    /// bound (step::beyondBound), counted on the device.
    int diverged = 0;
    bool ok = true; ///< false: `error` says why; the host arrays are unspecified
    const char* error = nullptr;
};

/// What DWSolver::getRoutingStep's search for the critical element needs.
struct DwCourantStep {
    double fixed_step = 0.0;     ///< ROUTING_STEP, s; only a smaller step counts
    double courant_factor = 0.0; ///< the COURANT factor applied to each link's step
    bool upload_all = false;     ///< as DwDeviceStep::upload_all
    /// Reduced path: false when the host's public arrays are older than the device's, so they
    /// are not compared (DwDeviceStep::compare).
    bool compare = true;
    step::Stats stats{}; ///< host statistics arrays, uploaded with upload_all

    /// Every array, as in DwDeviceStep. The search reads the node depths and the link flows and
    /// volumes as the host holds them now; it changes no state.
    step::Arrays host{};
};

/// One pull(): solver-only arrays to bring back to the host.
struct DwDevicePull {
    unsigned groups = 0; ///< kDwPull* bits

    /// Host arrays to fill: the solver-only pointers of step::Arrays (DWSolver::solverArrays).
    step::Arrays host{};
};

/// The smallest Courant step below fixed_step and the element that sets it.
struct DwCourantResult {
    double dt = 0.0; ///< that step, s, before the minimum-step floor; fixed_step if none
    int link = -1;   ///< the link setting it, or -1
    int node = -1;   ///< the node setting it, or -1
    bool ok = true;  ///< false: `error` says why
    const char* error = nullptr;
};

/**
 * @brief Device Picard loop of the classic dynamic wave solver.
 *
 * Owned by DWSolver through a shared_ptr whose deleter is the plugin's destroy entry point; the
 * virtual destructor keeps deletion across the plugin boundary correct under the shared C++ ABI
 * the GPU plugins already require (GpuPluginAbi.h).
 */
class IDwDeviceMarcher {
public:
    virtual ~IDwDeviceMarcher() = default;

    /// Allocate the device arrays for a network. Called once, after DWSolver::init.
    virtual void bind(const DwDeviceNetwork& network) = 0;

    /// Bring the device up to date with the host, run the Picard loop of one routing step there,
    /// and download the public state.
    virtual DwDeviceResult execute(const DwDeviceStep& step) = 0;

    /// Bring the device up to date with the host and search the links, then the nodes, for the
    /// smallest Courant step, as DWSolver::getRoutingStep does; a tie goes to the element searched
    /// first.
    virtual DwCourantResult courantStep(const DwCourantStep& step) = 0;

    /// Copy solver-only arrays from the device to the host. The device keeps its copy.
    virtual DwDeviceResult pull(const DwDevicePull& request) = 0;

    /// Reduced path: update the per-element statistics of the step just run on the device.
    virtual DwDeviceResult statistics(const DwDeviceStats& request) = 0;

    /// Reduced path: half a step of every node's inflow and outflow volume
    /// (SWMMEngine::accumulateNodeRoutingTotals), on the device.
    virtual DwDeviceResult totals(double half_step) = 0;

    /// Reduced path: the routing mass balance's node terms of the step just run, and the system
    /// sums, formed on the device; only the sums come back.
    virtual DwDeviceResult balance(const DwDeviceBalance& request) = 0;

    /// Reduced path: copy every public array, the old values and the statistics to the host.
    /// The device keeps its copy.
    virtual DwDeviceResult sync(const DwDeviceSync& request) = 0;

    /// Reduced path: at a report time, interpolate the node and link results between the step's
    /// start and end state, convert them to display units and cast them to float on the device,
    /// as SWMMEngine::postOutputSnapshot and the binary output do, and download them; update
    /// NodeData::stat_max_rpt_depth on the device.
    virtual DwDeviceResult output(const DwDeviceOutput& request) = 0;

    /// Short backend label for logs, e.g. "omp" or "cuda".
    virtual const char* label() const noexcept = 0;
};

} // namespace openswmm::dynwave

#endif // OPENSWMM_ENGINE_DW_DEVICE_MARCHER_HPP
