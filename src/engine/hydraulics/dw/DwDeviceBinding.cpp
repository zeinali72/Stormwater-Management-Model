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
 * @file      DwDeviceBinding.cpp
 * @brief     DWSolver's side of the device Picard loop: scope, arrays, steps and pulls.
 *
 * @details These DWSolver members connect the classic dynamic wave solver to a device marcher
 *          (DwDeviceMarcher.hpp). deviceScope() says whether a model is inside the device path's
 *          scope; attachDeviceMarcher() binds a marcher to the network; deviceArrays() and
 *          solverArrays() point a step::Arrays at the solver's and the context's arrays;
 *          executeOnDevice() and courantStepOnDevice() run a routing step's Picard loop and the
 *          Courant step search on the marcher, called from DWSolver::execute and
 *          DWSolver::getRoutingStep; pullDeviceState() brings solver-only arrays back to the
 *          host; deviceStepAllowed() detaches the marcher when an input outside the scope
 *          appears during the run. chooseReducedPath() decides whether the run takes the
 *          reduced path, on which the step's host passes over the routing state run on the
 *          device; syncHost() and leaveReducedPath() bring that state back to the host,
 *          deviceStatistics() keeps the per-element statistics on the device, and
 *          deviceOutput() forms the report-time results there, deviceRoutingTotals() and
 *          deviceMassBalance() the node totals and the system sums.
 *
 * @see DwDeviceMarcher.hpp, ../DynamicWave.hpp
 * @ingroup engine_hydraulics
 *
 * @author    Farzan Zeinali
 * @license   Apache-2.0
 */

#include "../DynamicWave.hpp"
#include "DwDeviceMarcher.hpp"
#include "DwKernels.hpp"
#include "../../core/ErrorCodes.hpp"
#include "../../core/SimulationContext.hpp"
#include "../../core/UnitConversion.hpp"
#include "../../transport/components/ReactionModule/ReactionLegacyBinding.hpp"
#include "../../../../include/openswmm/plugin_sdk/SimulationSnapshot.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace openswmm {
namespace dynwave {

std::string DWSolver::deviceScope(const SimulationContext& ctx) const {
    if (surcharge_method != SurchargeMethod::EXTRAN && surcharge_method != SurchargeMethod::SLOT)
        return "SURCHARGE_METHOD is not EXTRAN or SLOT";
    if (node_continuity != NodeContinuity::EXPLICIT)
        return "NODE_CONTINUITY is not EXPLICIT";
    if (anderson_accel)
        return "Anderson acceleration";
    if (unsteady_friction != 0)
        return "unsteady friction";

    const auto& nodes = ctx.nodes;
    for (int i = 0; i < n_nodes_; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        const std::string name = ctx.node_names.name_of(i);
        const NodeType type = nodes.type[ui];
        if (type != NodeType::JUNCTION && type != NodeType::OUTFALL)
            return "node " + name + " is not a junction or outfall";
        if (ui < nodes.is_virtual.size() && nodes.is_virtual[ui])
            return "virtual junction " + name;
        if (ui < nodes.is_inlet.size() && nodes.is_inlet[ui])
            return "inlet junction " + name;
        if (ctx.node_subtypes.storage_row(i) >= 0)
            return "node " + name + " has a storage row";
        if (nodes.storage_area[ui] > 0.0)
            return "junction " + name + " has a chamber area";
        if (ui < ctx.coupled_node.size() && ctx.coupled_node[ui])
            return "2D-coupled node " + name;
        const int row = ctx.node_subtypes.outfall_row(i);
        if (type == NodeType::OUTFALL && row < 0)
            return "outfall " + name + " has no outfall row";
        if (type == NodeType::OUTFALL) {
            const OutfallType bc =
                ctx.node_subtypes.outfalls.bc_type[static_cast<std::size_t>(row)];
            if (bc != OutfallType::FREE && bc != OutfallType::NORMAL && bc != OutfallType::FIXED)
                return "outfall " + name + " is not FREE, NORMAL or FIXED";
        }
    }
    if (ctx.inlet_usages.count() > 0)
        return "street inlets";
    if (!ctx.surface_outfall_link_limit.empty())
        return "2D surface outfall coupling";

    const auto& links = ctx.links;
    const auto& CD = ctx.link_subtypes.conduits;
    for (int j = 0; j < n_links_; ++j) {
        const auto uj = static_cast<std::size_t>(j);
        const std::string name = ctx.link_names.name_of(j);
        if (links.type[uj] != LinkType::CONDUIT)
            return "link " + name + " is not a conduit";
        const XsectShape shape = links.xsect_shape[uj];
        if (shape != XsectShape::CIRCULAR && shape != XsectShape::RECT_CLOSED)
            return "conduit " + name + " is not CIRCULAR or RECT_CLOSED";
        const int row = ctx.link_subtypes.conduit_row(j);
        if (row < 0)
            return "conduit " + name + " has no conduit row";
        const auto ur = static_cast<std::size_t>(row);
        if (CD.barrels[ur] != 1)
            return "conduit " + name + " has more than one barrel";
        if (CD.culvert_code[ur] != 0)
            return "conduit " + name + " is a culvert";
        if (CD.seep_rate[ur] != 0.0)
            return "conduit " + name + " seeps";
        if (ur < CD.gw_coupled.size() && CD.gw_coupled[ur])
            return "conduit " + name + " is aquifer-coupled";
    }
    if (n_conduits_ == 0)
        return "a network with no conduits";
    // The device arrays are indexed by conduit; with every link a conduit, conduit c must be link
    // c and ConduitData row c, so the solver's link arrays serve as conduit arrays as they are.
    for (int ci = 0; ci < n_conduits_; ++ci) {
        const auto uci = static_cast<std::size_t>(ci);
        if (tile_uj_[uci] != ci || tile_crow_[uci] != ci)
            return "conduit rows out of link order";
    }
    return {};
}

step::Arrays DWSolver::solverArrays() {
    step::Arrays A;
    A.n_nodes = n_nodes_;
    A.n_conduits = n_conduits_;
    A.area_old = area_old_.data();
    A.node_converged = xnode_.converged.data();
    A.node_sumdqdh = xnode_.sumdqdh.data();
    A.node_new_surf_area = xnode_.new_surf_area.data();
    A.node_old_surf_area = xnode_.old_surf_area.data();
    A.node_is_surcharged = xnode_.is_surcharged.data();
    A.node_dydt = xnode_.dYdT.data();
    A.conduit_q1 = q1_.data();
    A.conduit_bypassed = bypassed_.data();
    A.depth1 = depth1_.data();
    A.depth2 = depth2_.data();
    A.depth_mid = depth_mid_.data();
    A.h1 = h1_.data();
    A.h2 = h2_.data();
    A.fasnh = fasnh_.data();
    A.width1 = width1_.data();
    A.width2 = width2_.data();
    A.width_mid = width_mid_.data();
    A.surf_area1 = surf_area1_.data();
    A.surf_area2 = surf_area2_.data();
    A.area1 = area1_.data();
    A.area2 = area2_.data();
    A.area_mid = area_mid_.data();
    A.hrad1 = hrad1_.data();
    A.hrad_mid = hrad_mid_.data();
    A.wcap_d1 = wcap_d1_.data();
    A.wcap_d2 = wcap_d2_.data();
    A.wcap_dm = wcap_dm_.data();
    A.new_flow = new_flow_.data();
    A.dqdh = dqdh_.data();
    A.velocity = velocity_.data();
    A.froude = froude_.data();
    A.sigma = sigma_.data();
    static_assert(sizeof(MomentumCategory) == sizeof(std::uint8_t) &&
                      static_cast<std::uint8_t>(MomentumCategory::SKIP_DRY) == step::kSkipDry &&
                      static_cast<std::uint8_t>(MomentumCategory::MANNING_OPEN) ==
                          step::kManningOpen &&
                      static_cast<std::uint8_t>(MomentumCategory::MANNING_CLOSED_FS) ==
                          step::kManningClosedFs &&
                      static_cast<std::uint8_t>(MomentumCategory::MANNING_CLOSED_FULL) ==
                          step::kManningClosedFull,
                  "step::k* momentum codes must match MomentumCategory");
    A.category = reinterpret_cast<std::uint8_t*>(category_.data());
    return A;
}

step::Arrays DWSolver::deviceArrays(SimulationContext& ctx) {
    step::Arrays A = solverArrays();
    A.surcharge_method = static_cast<int>(surcharge_method);
    A.omega = omega;
    A.normal_flow_ltd = ctx.options.normal_flow_ltd;
    A.inertial_damping = ctx.options.inertial_damping;
    A.head_tol = head_tol;
    A.min_surf_area = min_surf_area_;
    A.allow_ponding = ctx.options.allow_ponding ? 1 : 0;

    A.node_invert = ctx.nodes.invert_elev.data();
    A.node_is_outfall = device_outfalls_.is_outfall.data();
    A.node_outfall_flap = device_outfalls_.flap.data();
    A.node_outfall_link = device_outfalls_.link.data();
    A.node_outfall_type = device_outfalls_.type.data();
    A.node_outfall_offset = device_outfalls_.offset.data();
    A.node_outfall_stage = device_outfalls_.stage.data();

    A.n_csr = static_cast<int>(csr_link_.size());
    A.csr_row = csr_row_.data();
    A.csr_link = csr_link_.data();
    A.csr_is_n2 = csr_is_n2_.data();

    const auto& nd = ctx.nodes;
    A.node_old_depth = nd.old_depth.data();
    A.node_old_volume = nd.old_volume.data();
    A.node_old_net_inflow = nd.old_net_inflow.data();
    A.node_lat_flow = nd.lat_flow.data();
    A.node_losses = nd.losses.data();
    A.node_full_depth = nd.full_depth.data();
    A.node_crown_elev = nd.crown_elev.data();
    A.node_ponded_area = nd.ponded_area.data();
    A.node_sur_depth = nd.sur_depth.data();
    A.node_rpt_full_volume = nd.rpt_full_volume.data();
    A.node_degree = nd.degree.data();
    A.node_full_volume = nd.full_volume.data();
    A.node_old_held_volume = nd.old_held_volume.data();
    A.node_old_inflow = nd.old_inflow.data();
    A.node_old_lat_flow = nd.old_lat_flow.data();

    A.conduit_link = tile_uj_.data();
    A.conduit_n1 = tile_n1_.data();
    A.conduit_n2 = tile_n2_.data();
    A.conduit_shape = tile_xsect_batch_shape_.data();
    A.conduit_has_offset = tile_has_offset_.data();
    A.conduit_offset1 = tile_z1_off_.data();
    A.conduit_offset2 = tile_z2_off_.data();
    A.conduit_y_full = tile_y_full_.data();
    A.conduit_a_full = tile_a_full_.data();
    A.conduit_r_full = tile_r_full_.data();
    A.conduit_w_max = tile_w_max_.data();
    A.conduit_s_full = ctx.links.xsect_s_full.data();
    A.conduit_s_max = ctx.links.xsect_s_max.data();
    A.conduit_length = tile_length_.data();
    A.conduit_beta = tile_beta_.data();
    A.conduit_q_max = tile_q_max_.data();
    A.conduit_links_length = tile_links_length_.data();
    A.conduit_mod_length = ctx.link_subtypes.conduits.mod_length.data();
    A.conduit_rough_factor = tile_rough_factor_.data();
    A.conduit_barrels = tile_barrels_d_.data();
    A.conduit_is_closed = tile_is_closed_.data();
    A.conduit_has_losses = tile_has_losses_.data();
    A.conduit_loss_inlet = tile_loss_inlet_.data();
    A.conduit_loss_outlet = tile_loss_outlet_.data();
    A.conduit_loss_avg = tile_loss_avg_.data();
    A.conduit_q_limit = tile_q_limit_.data();
    A.conduit_has_flap_gate = tile_has_flap_gate_.data();
    A.conduit_direction = tile_direction_.data();
    A.conduit_q_full = ctx.link_subtypes.conduits.q_full.data();
    A.conduit_cd_length = ctx.link_subtypes.conduits.length.data();
    A.conduit_slope = ctx.link_subtypes.conduits.slope.data();

    A.conduit_setting = ctx.links.setting.data();
    A.conduit_old_flow = ctx.links.old_flow.data();
    A.link_old_depth = ctx.links.old_depth.data();
    A.link_old_volume = ctx.links.old_volume.data();

    A.node_depth = ctx.nodes.depth.data();
    A.node_head = ctx.nodes.head.data();
    A.node_volume = ctx.nodes.volume.data();
    A.node_overflow = ctx.nodes.overflow.data();
    A.node_held_volume = ctx.nodes.held_volume.data();
    A.node_inflow = ctx.nodes.inflow.data();
    A.node_outflow = ctx.nodes.outflow.data();

    // FlowClass is an int8_t enumeration, stored as the kernels' codes.
    A.flow_class = reinterpret_cast<std::int8_t*>(ctx.links.flow_class.data());

    // In scope, conduit c is link c and ConduitData row c (deviceScope).
    A.link_flow = ctx.links.flow.data();
    A.link_dqdh = ctx.links.dqdh.data();
    A.link_depth = ctx.links.depth.data();
    A.link_volume = ctx.links.volume.data();
    auto& conduits = ctx.link_subtypes.conduits;
    A.full_state = conduits.full_state.data();
    A.inlet_control = conduits.inlet_control.data();
    A.normal_flow_limited = conduits.normal_flow_limited.data();

    A.tables = step::hostTables();
    return A;
}

step::Stats DWSolver::statArrays(SimulationContext& ctx) {
    auto& nd = ctx.nodes;
    auto& lk = ctx.links;
    step::Stats S;
    S.node_sum_depth = nd.stat_sum_depth.data();
    S.node_max_depth = nd.stat_max_depth.data();
    S.node_max_depth_date = nd.stat_max_depth_date.data();
    S.node_max_overflow = nd.stat_max_overflow.data();
    S.node_max_overflow_date = nd.stat_max_overflow_date.data();
    S.node_time_flooded = nd.stat_time_flooded.data();
    S.node_vol_flooded = nd.stat_vol_flooded.data();
    S.node_time_surcharged = nd.stat_time_surcharged.data();
    S.node_max_lat_inflow = nd.stat_max_lat_inflow.data();
    S.node_max_total_inflow = nd.stat_max_total_inflow.data();
    S.node_max_inflow_date = nd.stat_max_inflow_date.data();
    S.node_lat_inflow_vol = nd.stat_lat_inflow_vol.data();
    S.node_outfall_avg_flow = nd.stat_outfall_avg_flow.data();
    S.node_outfall_max_flow = nd.stat_outfall_max_flow.data();
    S.node_outfall_periods = nd.stat_outfall_periods.data();
    S.node_max_rpt_depth = nd.stat_max_rpt_depth.data();
    S.node_total_inflow_vol = nd.stat_total_inflow_vol.data();
    S.node_total_outflow_vol = nd.stat_total_outflow_vol.data();
    S.outfall_water_m3 = ctx.outfall_exports.water_m3.data();
    S.outfall_reverse_m3 = ctx.outfall_exports.reverse_m3.data();
    S.link_max_flow = lk.stat_max_flow.data();
    S.link_max_flow_date = lk.stat_max_flow_date.data();
    S.link_vol_flow = lk.stat_vol_flow.data();
    S.link_max_veloc = lk.stat_max_veloc.data();
    S.link_max_filling = lk.stat_max_filling.data();
    S.link_vol_dt = lk.stat_vol_dt.data();
    static_assert(step::kFlowClasses == LinkData::N_FLOW_CLASSES,
                  "step::kFlowClasses must match LinkData::N_FLOW_CLASSES");
    S.link_flow_class = lk.stat_flow_class.data();
    S.link_time_full_both = lk.stat_time_full_both.data();
    S.link_time_surcharged = lk.stat_time_surcharged.data();
    S.link_time_full_upstream = lk.stat_time_full_upstream.data();
    S.link_time_full_dnstream = lk.stat_time_full_dnstream.data();
    S.link_time_capacity_limited = lk.stat_time_capacity_limited.data();
    S.link_norm_ltd = lk.stat_norm_ltd.data();
    S.link_inlet_ctrl = lk.stat_inlet_ctrl.data();
    S.link_flow_turn_sign = lk.stat_flow_turn_sign.data();
    S.link_flow_turns = lk.stat_flow_turns.data();
    return S;
}

DwDeviceLink::DwDeviceLink(const DwDeviceLink& other) {
    if (other.marcher && other.current &&
        (other.host_groups != kDwPullAll || (other.reduced && other.host_stale)))
        throw std::logic_error(
            "copy of a dynamic wave solver whose state is on the device; pull it first");
}

DwDeviceLink& DwDeviceLink::operator=(const DwDeviceLink& other) {
    if (this != &other) {
        DwDeviceLink copy(other);
        *this = std::move(copy);
    }
    return *this;
}

void DWSolver::pullDeviceState(unsigned groups) const {
    if (!device_.marcher || !device_.current)
        return;
    const unsigned missing = groups & kDwPullAll & ~device_.host_groups;
    if (missing == 0)
        return;
    DwDevicePull request;
    request.groups = missing;
    // The solver is never a const object: Router and RestartState own it as a plain member.
    request.host = const_cast<DWSolver*>(this)->solverArrays();
    const DwDeviceResult r = device_.marcher->pull(request);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device state download failed: ") +
                                 (r.error ? r.error : "unknown error"));
    device_.host_groups |= r.pulled;
}

void DWSolver::attachDeviceMarcher(std::shared_ptr<IDwDeviceMarcher> marcher,
                                   const SimulationContext& ctx) {
    // Called after init(), which has replaced every array: the old device state is dropped.
    device_ = DwDeviceLink{};
    if (!marcher)
        return;
    static_assert(step::kOutfallFree == static_cast<int>(OutfallType::FREE) &&
                      step::kOutfallNormal == static_cast<int>(OutfallType::NORMAL) &&
                      step::kOutfallFixed == static_cast<int>(OutfallType::FIXED),
                  "step::kOutfall* codes must match OutfallType");
    const auto nn = static_cast<std::size_t>(n_nodes_);
    DwDeviceOutfalls& o = device_outfalls_;
    o.is_outfall.assign(nn, 0);
    o.flap.assign(nn, 0);
    o.link.assign(nn, -1);
    o.type.assign(nn, step::kOutfallFree);
    o.offset.assign(nn, 0.0);
    o.stage.assign(nn, 0.0);
    o.nodes.clear();
    // deviceScope() has checked every outfall has a row of type FREE, NORMAL or FIXED; the
    // outfall-to-link map (outfall::buildOutfallLinkMap) is built before init().
    const auto& outs = ctx.node_subtypes.outfalls;
    for (int i = 0; i < n_nodes_; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        if (ctx.nodes.type[ui] != NodeType::OUTFALL)
            continue;
        o.is_outfall[ui] = 1;
        o.nodes.push_back(i);
        const auto r = static_cast<std::size_t>(ctx.node_subtypes.outfall_row(i));
        o.flap[ui] = outs.has_flap_gate[r] ? 1 : 0;
        o.link[ui] = outs.link_idx[r];
        o.type[ui] = static_cast<int>(outs.bc_type[r]);
        o.offset[ui] = outs.link_offset[r];
        o.stage[ui] = outs.param[r];
    }
    DwDeviceNetwork network;
    network.host = deviceArrays(const_cast<SimulationContext&>(ctx));
    marcher->bind(network);
    device_.marcher = std::move(marcher);
}

const char* DWSolver::deviceUncovered(const SimulationContext& ctx) {
    const char* why = nullptr;
    for (std::size_t i = 0; i < ctx.coupled_node.size() && !why; ++i)
        if (ctx.coupled_node[i])
            why = "a 2D-coupled node";
    if (!why && !ctx.surface_outfall_link_limit.empty())
        why = "2D surface outfall coupling";
    const auto& ramp = ctx.node_subtypes.outfalls.ramp_2d;
    for (std::size_t r = 0; r < ramp.size() && !why; ++r)
        if (ramp[r] > 0.0)
            why = "a 2D tailwater at an outfall";
    const auto& f = ctx.forcing;
    for (std::size_t i = 0; i < f.node_head_boundary_mode.size() && !why; ++i)
        if (f.node_head_boundary_mode[i] == ForcingMode::OVERRIDE &&
            ctx.nodes.type[i] == NodeType::OUTFALL)
            why = "an outfall stage forced through the API";
    for (std::size_t j = 0; j < f.link_seepage_mode.size() && !why; ++j)
        if (f.link_seepage_mode[j] != ForcingMode::NONE)
            why = "conduit seepage forced through the API";
    const auto& gw = ctx.link_subtypes.conduits.gw_coupled;
    for (std::size_t r = 0; r < gw.size() && !why; ++r)
        if (gw[r])
            why = "an aquifer-coupled conduit";
    return why;
}

bool DWSolver::deviceStepAllowed(SimulationContext& ctx) {
    const char* why = deviceUncovered(ctx);
    if (!why)
        return true;
    // beforeDeviceStep leaves the reduced path before the host passes it skips; arriving here on
    // it would run the CPU loop on a state the host never rolled.
    if (device_.reduced)
        throw std::logic_error(std::string("dynamic wave device: ") + why +
                               " appeared during a step on the reduced path");

    std::string token = device_.marcher->label();
    for (char& c : token)
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    ctx.warnings.push_back(
        format_warning(WARN_DW_BACKEND_CPU, token, std::string("(") + why + " during the run)"));
    // The CPU loop runs from here on, on the host's arrays.
    pullDeviceState(kDwPullAll);
    device_ = DwDeviceLink{};
    return false;
}

int DWSolver::executeOnDevice(SimulationContext& ctx, double dt, bool& converged) {
    DwDeviceStep step;
    step.dt = dt;
    step.max_trials = max_trials;
    step.upload_all = !device_.current;
    step.reduced = device_.reduced;
    step.compare = !device_.reduced || device_.host_written;
    step.stats = statArrays(ctx);
    // swmm_node_set_head_boundary can make an outfall FIXED at a new stage during the run; the
    // marcher uploads the rows that changed.
    const auto& outs = ctx.node_subtypes.outfalls;
    for (const int i : device_outfalls_.nodes) {
        const auto r = static_cast<std::size_t>(ctx.node_subtypes.outfall_row(i));
        device_outfalls_.type[static_cast<std::size_t>(i)] = static_cast<int>(outs.bc_type[r]);
        device_outfalls_.stage[static_cast<std::size_t>(i)] = outs.param[r];
    }
    step.host = deviceArrays(ctx);
    // From here the device holds the latest solver-only arrays, also when the call fails.
    device_.current = true;
    device_.host_groups = 0;
    const DwDeviceResult r = device_.marcher->execute(step);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device loop failed: ") +
                                 (r.error ? r.error : "unknown error"));
    device_.host_groups = r.pulled;
    if (device_.reduced) {
        device_.host_stale = true;
        device_.host_written = false;
        device_.diverged = r.diverged;
        device_.sums_fresh = false;
    }
    converged = r.converged;
    return r.iterations;
}

void DWSolver::courantStepOnDevice(SimulationContext& ctx, double fixed_step, double courant_factor,
                                   double& dt_min, int& min_link, int& min_node) {
    DwCourantStep in;
    in.fixed_step = fixed_step;
    in.courant_factor = courant_factor;
    in.upload_all = !device_.current;
    in.compare = !device_.reduced || device_.host_written;
    in.host = deviceArrays(ctx);
    in.stats = statArrays(ctx);
    const DwCourantResult r = device_.marcher->courantStep(in);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device Courant step failed: ") +
                                 (r.error ? r.error : "unknown error"));
    if (in.upload_all) {
        device_.current = true;
        device_.host_groups = kDwPullAll;
    }
    dt_min = r.dt;
    min_link = r.link;
    min_node = r.node;
}

static std::string reducedPathRefusal(const SimulationContext& ctx) {
    const auto& o = ctx.options;
    if (o.rpt_averages)
        return "REPORT AVERAGES";
    if (o.skip_steady_state)
        return "SKIP_STEADY_STATE";
    if (!ctx.events.empty())
        return "[EVENTS]";
    if (ctx.n_pollutants() > 0 || ctx.n_reported_species() > 0 ||
        (!o.ignore_quality &&
         (o.water_age || o.heat_transport || transport::legacyReactionsActive(ctx))))
        return "water quality";
    if (!ctx.files.outflows_path.empty())
        return "SAVE OUTFLOWS";
    // The next runoff step reads what the routing mass balance gives a subcatchment.
    const auto& route_to = ctx.node_subtypes.outfalls.route_to;
    if (std::any_of(route_to.begin(), route_to.end(), [](int sc) { return sc >= 0; }))
        return "an outfall routed to a subcatchment";
    const auto& aq = ctx.subcatches.gw_aquifer;
    if (std::any_of(aq.begin(), aq.end(), [](int a) { return a >= 0; }))
        return "groundwater";
    if (const char* trace = std::getenv("SWMM_TRACE_RSTEP"); trace && *trace)
        return "SWMM_TRACE_RSTEP";
    return {};
}

void DWSolver::chooseReducedPath(const SimulationContext& ctx, const char* engine_reader) {
    device_.reduced = false;
    device_.host_stale = false;
    device_.host_written = false;
    if (!device_.marcher)
        return;
    const std::string why = engine_reader ? std::string(engine_reader) : reducedPathRefusal(ctx);
    device_.reduced = why.empty();
    if (device_.reduced)
        std::fprintf(stderr, "[openswmm DW] reduced path: the routing state stays on the "
                             "device between host reads\n");
    else
        std::fprintf(stderr,
                     "[openswmm DW] per-step path: %s reads the routing state every "
                     "step\n",
                     why.c_str());
}

void DWSolver::syncHost(SimulationContext& ctx, bool written) {
    if (!device_.marcher || !device_.reduced)
        return;
    if (device_.host_stale) {
        DwDeviceSync request;
        request.host = deviceArrays(ctx);
        request.stats = statArrays(ctx);
        const DwDeviceResult r = device_.marcher->sync(request);
        if (!r.ok)
            throw std::runtime_error(std::string("dynamic wave device state download failed: ") +
                                     (r.error ? r.error : "unknown error"));
        device_.host_stale = false;
    }
    if (written)
        device_.host_written = true;
}

void DWSolver::leaveReducedPath(SimulationContext& ctx) {
    if (!device_.marcher || !device_.reduced)
        return;
    syncHost(ctx, true);
    // The mirror now holds what the host holds; every later step compares and downloads it all.
    device_.reduced = false;
    device_.host_written = false;
    device_.sums_fresh = false;
}

void DWSolver::beforeDeviceStep(SimulationContext& ctx, const char* engine_reader) {
    if (!device_.marcher || !device_.reduced)
        return;
    if (const char* why = engine_reader ? engine_reader : deviceUncovered(ctx)) {
        std::fprintf(stderr, "[openswmm DW] per-step path from here: %s\n", why);
        leaveReducedPath(ctx);
        return;
    }
    // SWMMEngine::applyForcings reads and writes link flows and settings on the host.
    const auto& f = ctx.forcing;
    const auto forced = [](ForcingMode m) { return m != ForcingMode::NONE; };
    if (std::any_of(f.link_flow_mode.begin(), f.link_flow_mode.end(), forced) ||
        std::any_of(f.link_setting_mode.begin(), f.link_setting_mode.end(), forced))
        syncHost(ctx, true);
}

bool DWSolver::deviceOutput(SimulationContext& ctx, double weight, bool values) {
    if (!device_.marcher || !device_.reduced)
        return false;
    const auto du = ucf::DisplayUnits::from(ctx.options);
    DwDeviceOutput request;
    request.weight = weight;
    request.length = du.length;
    request.flow = du.flow;
    request.volume = du.volume;
    request.signed_heads = ctx.options.report_signed_heads;
    if (values) {
        device_.output.resize(static_cast<std::size_t>(kDwNodeOutputs) * n_nodes_ +
                              static_cast<std::size_t>(kDwLinkOutputs) * n_conduits_);
        request.values = device_.output.data();
    }
    const DwDeviceResult r = device_.marcher->output(request);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device report output failed: ") +
                                 (r.error ? r.error : "unknown error"));
    return true;
}

float DWSolver::deviceStoredVolume() const noexcept {
    // SWMMEngine::postOutputSnapshot's REAL4 sum, node volumes then link volumes, in index order.
    const auto nn = static_cast<std::size_t>(n_nodes_);
    const auto nc = static_cast<std::size_t>(n_conduits_);
    const float* node_volume = device_.output.data() + 2 * nn;
    const float* link_volume =
        device_.output.data() + static_cast<std::size_t>(kDwNodeOutputs) * nn + 3 * nc;
    float total = 0.0f;
    for (std::size_t i = 0; i < nn; ++i)
        total += node_volume[i];
    for (std::size_t c = 0; c < nc; ++c)
        total += link_volume[c];
    return total;
}

void DWSolver::fillDeviceOutput(NodeSnapshot& nodes, LinkSnapshot& links) const {
    const auto nn = static_cast<std::size_t>(n_nodes_);
    const auto nc = static_cast<std::size_t>(n_conduits_);
    const float* v = device_.output.data();
    std::vector<double>* node_fields[kDwNodeOutputs] = {&nodes.depth,        &nodes.head,
                                                        &nodes.volume,       &nodes.lateral_inflow,
                                                        &nodes.total_inflow, &nodes.overflow};
    for (auto* field : node_fields) {
        field->assign(v, v + nn);
        v += nn;
    }
    std::vector<double>* link_fields[kDwLinkOutputs] = {&links.flow, &links.depth, &links.velocity,
                                                        &links.volume, &links.capacity};
    for (auto* field : link_fields) {
        field->assign(v, v + nc);
        v += nc;
    }
}

bool DWSolver::deviceStatistics(double dt, double date, bool update) {
    if (!device_.marcher || !device_.reduced)
        return false;
    DwDeviceStats request;
    request.dt = dt;
    request.date = date;
    request.update = update;
    const DwDeviceResult r = device_.marcher->statistics(request);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device statistics failed: ") +
                                 (r.error ? r.error : "unknown error"));
    return true;
}

bool DWSolver::deviceRoutingTotals(double half_step) {
    // Before the first device step (or after invalidateDevice) the host holds the latest state:
    // it adds the half step itself, and the first step uploads its totals.
    if (!device_.marcher || !device_.reduced || !device_.current)
        return false;
    const DwDeviceResult r = device_.marcher->totals(half_step);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device routing totals failed: ") +
                                 (r.error ? r.error : "unknown error"));
    device_.host_stale = true;
    return true;
}

const double* DWSolver::deviceMassBalance(double dt) {
    if (!device_.marcher || !device_.reduced)
        return nullptr;
    DwDeviceBalance request;
    request.dt = dt;
    request.sums = device_.sums;
    const DwDeviceResult r = device_.marcher->balance(request);
    if (!r.ok)
        throw std::runtime_error(std::string("dynamic wave device system sums failed: ") +
                                 (r.error ? r.error : "unknown error"));
    device_.host_stale = true;
    device_.sums_fresh = true;
    return device_.sums;
}

const double* DWSolver::deviceSums() const noexcept {
    return device_.marcher && device_.reduced && device_.sums_fresh ? device_.sums : nullptr;
}

} // namespace dynwave
} // namespace openswmm
