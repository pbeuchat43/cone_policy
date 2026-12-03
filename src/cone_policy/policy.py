# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Ego-frame cone mapping, Delaunay gate traversal and Ackermann pure pursuit.

Input axes are base_link (+X forward, +Y left, +yaw counterclockwise). No
track side, survey, global pose or absolute odometry is needed.
"""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay, QhullError

from .policy_parameters import PARAMS


CONE_ESTIMATION = PARAMS.cone_estimation
GATES = PARAMS.gates
ROWS = PARAMS.row_evidence
BOUNDARY = PARAMS.boundary
PURSUIT = PARAMS.pursuit
FOOTPRINT = PARAMS.footprint
SPEED_LIMITS = PARAMS.speed
VEHICLE = PARAMS.vehicle

WIDTH = GATES.nominal_width_m
WHEELBASE = VEHICLE.wheelbase_m
REAR_X = -WHEELBASE/2
FRONT_FROM_REAR_M = WHEELBASE + VEHICLE.front_overhang_m
LOOKAHEAD = PURSUIT.lookahead_m
SPEED = PARAMS.modes.cruise_speed_m_per_s
MAX_STEERING = PURSUIT.max_steering_rad
HORIZON = GATES.horizon_m
MIN_CONE_CLEARANCE = VEHICLE.half_width_m + VEHICLE.cone_radius_m + FOOTPRINT.centerline_margin_m
EUCLIDEAN_GATE = CONE_ESTIMATION.association_distance_m
CHI2_GATE = CONE_ESTIMATION.association_chi2


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def predict(point, covariance, delta, delta_cov):
    """Inverse ego motion. Delta covariance is (dx,dy,dyaw) in the prior base."""
    r = rotation(-delta[2])
    updated = r @ (point - delta[:2])
    g = np.column_stack((-r, [updated[1], -updated[0]]))
    return updated, r @ covariance @ r.T + g @ delta_cov @ g.T


def associate(cone_estimates, observations):
    """Maximum-cardinality gated assignment, then minimum total squared Mahalanobis distance."""
    if not cone_estimates or not observations:
        return []
    measurements = np.asarray([z for z, _ in observations])
    noises = np.asarray([r for _, r in observations])
    n, m = len(cone_estimates), len(observations)
    # A dummy column per cone estimate lets it remain unmatched. Missing one permitted
    # pair costs more than the largest possible difference between full matches.
    miss = (min(m,n)+1)*CHI2_GATE
    costs = np.full((n, m+n), miss)
    for i, (mean, p) in enumerate(cone_estimates):
        d = measurements-mean
        innovation = p+noises
        solved = np.linalg.solve(innovation, d[...,None])[...,0]
        distance = np.einsum("ij,ij->i", d, solved)
        allowed = (np.einsum("ij,ij->i",d,d) <= EUCLIDEAN_GATE**2) & (distance <= CHI2_GATE)
        costs[i,:m] = np.where(allowed, distance, miss*2)
    rows, cols = linear_sum_assignment(costs)
    return [(int(i),int(j)) for i,j in zip(rows,cols) if j<m and costs[i,j] < miss]


def delaunay(points):
    if len(points)<3:
        return []
    try:
        return [tuple(map(int,t)) for t in Delaunay(points).simplices]
    except QhullError:
        return []


@dataclass
class ConeEstimate:
    """One remembered cone in the chassis frame. The creating observation counts as one."""

    cone_id: int
    mean: np.ndarray
    covariance: np.ndarray
    observation_count: int = 1
    unseen: float = 0.

    @property
    def is_confirmed(self) -> bool:
        return self.observation_count >= CONE_ESTIMATION.min_confirmed_observation_count


def observation_noise(x, y):
    # Cone estimates summarize a central depth ROI. Range noise grows with
    # distance; rotation uncertainty enters separately through the VO Jacobian.
    distance = math.hypot(x,y)
    return np.diag([(CONE_ESTIMATION.observation_x_std_base_m + CONE_ESTIMATION.observation_x_std_per_m*distance)**2,
                    (CONE_ESTIMATION.observation_y_std_base_m + CONE_ESTIMATION.observation_y_std_per_m*distance)**2])


def angle_error(a, b):
    return abs(math.remainder(a-b, 2*math.pi))


@dataclass
class Gate:
    midpoint: np.ndarray
    edge: np.ndarray
    width: float
    cone_ids: tuple


MIN_GATE_WIDTH = GATES.min_width_m


def triangulate(cone_estimates):
    """Build the local gate graph once. An intervening landmark can split a gate."""
    gates = {}
    neighbours = defaultdict(list)
    points = np.array([estimate.mean for estimate in cone_estimates])
    triangles = delaunay(points)
    rejected = set()
    for i,(a,b,c) in enumerate(triangles):
        edges = []
        for u,v in ((a,b),(b,c),(c,a)):
            key = tuple(sorted((u,v)))
            if key in rejected:
                continue
            if key not in gates:
                edge = points[v]-points[u]
                length = math.hypot(*edge)
                if length < MIN_GATE_WIDTH:
                    rejected.add(key)
                    continue
                rel = points-points[u]
                fractions = rel@edge/(length*length)
                distances = np.abs(rel[:,0]*edge[1]-rel[:,1]*edge[0])/length
                strip = min(GATES.interior_max_distance_m, GATES.interior_distance_fraction*length)
                if np.any((fractions > GATES.interior_end_fraction)
                          & (fractions < 1 - GATES.interior_end_fraction) & (distances < strip)):
                    rejected.add(key)
                    continue
                midpoint = (points[u]+points[v])/2
                cone_ids = (cone_estimates[u].cone_id, cone_estimates[v].cone_id)
                gates[key] = Gate(midpoint, edge, length, cone_ids)
            edges.append(key)
        for key in edges:
            neighbours[key].extend((i,other) for other in edges if other!=key)
    return gates,neighbours,len(triangles)


def clear_segment(start, end, positions):
    segment = end-start
    fraction = np.clip(((positions-start) @ segment) / (segment@segment), 0., 1.)
    offset = positions-start-fraction[:,None]*segment
    return bool(np.all(np.einsum("ij,ij->i",offset,offset) >= MIN_CONE_CLEARANCE**2))


def clear_pursuit_arc(steer, length, positions, *, rejected_sweeps=None):
    """Check the footprint and optionally tally the geometric reason for a veto."""
    contact = _sweep_contact(steer, length, positions)
    if contact != "clear" and rejected_sweeps is not None:
        rejected_sweeps[contact] += 1
    return contact == "clear"


def _sweep_contact(steer, length, positions):
    """Sweep the candidate constant-steering body over a rear-axle travel distance.

    Camera/plant errors and steering lag are evaluated separately. Between
    samples a body point moves at most ds*(1 + r*abs(curvature)). Refine only
    when that bound leaves the measured flange clearance inconclusive.
    """
    curvature = math.tan(steer)/WHEELBASE
    # Bound the displacement of any body point about the rear axle.
    radius = math.hypot(max(FRONT_FROM_REAR_M, VEHICLE.rear_overhang_m), VEHICLE.half_width_m)
    if abs(curvature)<1e-8:
        dx = np.maximum.reduce([np.zeros(len(positions)),REAR_X-VEHICLE.rear_overhang_m-positions[:,0],
                                positions[:,0]-(REAR_X+length+FRONT_FROM_REAR_M)])
        dy = np.maximum(np.abs(positions[:,1])-VEHICLE.half_width_m,0.)
        distance_squared = np.min(dx*dx+dy*dy, initial=math.inf)
        if distance_squared >= VEHICLE.cone_radius_m**2:
            return "clear"
        if distance_squared == 0.:
            return "cone_center_in_footprint"
        return "possible_flange_brush" if distance_squared > 0. else "clearance_uncertain"
    search_radius = length + radius + math.ceil(VEHICLE.cone_radius_m*1000)/1000
    nearby = positions[np.hypot(positions[:,0]-REAR_X,positions[:,1]) <= search_radius]
    if not len(nearby):
        return "clear"
    flange_overlap = False
    for spacing in FOOTPRINT.sweep_spacings_m:
        n = max(1,math.ceil(length/spacing))
        yaw = np.linspace(0.,curvature*length,n+1)
        co,si = np.cos(yaw)[:,None],np.sin(yaw)[:,None]
        dx = nearby[:,0]-(REAR_X+si/curvature)
        dy = nearby[:,1]-(1.-co)/curvature
        along = dx*co+dy*si
        across = dy*co-dx*si
        gx = np.maximum(np.maximum(-VEHICLE.rear_overhang_m-along,along-FRONT_FROM_REAR_M),0.)
        gy = np.maximum(np.abs(across)-VEHICLE.half_width_m,0.)
        center_distance = math.sqrt(float(np.min(gx*gx+gy*gy)))
        if center_distance == 0.:
            return "cone_center_in_footprint"
        clearance = center_distance - VEHICLE.cone_radius_m
        flange_overlap = flange_overlap or clearance <= 0.
        sampling_bound = length/(2*n)*(1.+radius*abs(curvature))
        if flange_overlap:
            # Finer grids need not contain the earlier witness. Keep the veto;
            # call it a possible brush only if all centres clear the continuous arc.
            if center_distance > sampling_bound:
                return "possible_flange_brush"
        elif clearance > sampling_bound:
            return "clear"
    return "clearance_uncertain"


@dataclass
class _GatePath:
    path: list
    gate_cone_ids: list
    steering: float
    target: list
    sides: dict
    width: float


def select_path(cone_estimates, previous, lookahead=LOOKAHEAD, *, previous_width=None, continuing_row=False,
                sweep_distance=None, prior_sides=None):
    """Return the accepted Delaunay path, gate IDs and search diagnostics."""
    winner, info = _search_gate_paths(cone_estimates, previous, lookahead, previous_width=previous_width,
                                     continuing_row=continuing_row, sweep_distance=sweep_distance, prior_sides=prior_sides)
    if winner is None:
        return [], [], info
    return winner.path, winner.gate_cone_ids, info


def _search_gate_paths(cone_estimates, previous, lookahead, *, previous_width=None, continuing_row=False,
                       sweep_distance=None, prior_sides=None, rejected_sweeps=None):
    """Search forward paths through neighbouring triangles, validating each prospective winner.

    Width is measured normal to travel. A gradual change costs little and a
    wider opening can win outright when two distinct, fresh rows support it.
    """
    rear = np.array([REAR_X,0.])
    sweep_distance = lookahead if sweep_distance is None else sweep_distance
    gates,adjacent,n_triangles = triangulate(cone_estimates)
    positions = np.asarray([estimate.mean for estimate in cone_estimates])
    info = dict(triangle_count=n_triangles,candidate_gate_count=len(gates),best_path_update_count=0)
    confirmed = {estimate.cone_id for estimate in cone_estimates if estimate.is_confirmed}
    roots = []
    for key,gate in gates.items():
        if confirmed and not confirmed.issuperset(gate.cone_ids):
            continue
        dx,dy = gate.midpoint-rear
        width = abs(gate.edge[1])
        if (GATES.root_min_x_m < dx <= GATES.root_max_x_m
                and abs(dy) <= GATES.root_lateral_base_m + GATES.root_lateral_per_m*dx
                and width >= MIN_GATE_WIDTH and width >= GATES.min_transverse_fraction*gate.width
                and clear_segment(rear,gate.midpoint,positions)):
            roots.append((math.hypot(dx,dy),key))
    if not roots:
        return None, info
    roots.sort()
    prior_target = preferred_pursuit(previous,lookahead)[1] if len(previous)>1 else None
    group_end = roots[0][0] + GATES.root_distance_group_m
    best_score, winner = -math.inf, None
    transitions = {}
    by_id = {estimate.cone_id: estimate for estimate in cone_estimates}
    short_paths = []

    def consider(ids, score):
        nonlocal best_score, winner
        path = [rear.tolist()]+[gates[k].midpoint.tolist() for k in ids]
        steer,target = preferred_pursuit(path,lookahead)
        if target is None:
            return False
        shift = abs(target[1]-prior_target[1]) if prior_target else 0.
        score -= GATES.target_shift_penalty*shift
        if score <= best_score or not clear_pursuit_arc(steer, sweep_distance, positions, rejected_sweeps=rejected_sweeps):
            return False
        gate_cone_ids = [gates[k].cone_ids for k in ids]
        evidence = bilateral_evidence(path,gate_cone_ids,cone_estimates,
                    anchor_horizon=lookahead+ROWS.anchor_extension_m,relaxed=True,
                    previous_width=previous_width,confirm_near=continuing_row and shift>ROWS.transition_shift_m)
        if evidence is None:
            return False
        sides, width = evidence
        if prior_sides:
            conflicts = sum(cone_id in prior_sides and prior_sides[cone_id] != side
                            and by_id[cone_id].unseen <= FRESH_ROW_S
                            for cone_id, side in sides.items())
            score -= GATES.side_conflict_penalty*conflicts
        if score > best_score:
            winner = _GatePath(path, gate_cone_ids, steer, target, sides, width)
            best_score = score
            info['best_path_update_count'] += 1
            return True
        return False

    for distance,start in roots:
        if distance>group_end:
            if winner is not None:
                break
            group_end = distance + GATES.root_distance_group_m
        root=gates[start]
        heading=math.atan2(root.midpoint[1],root.midpoint[0]-REAR_X)
        width=abs(root.edge[1])
        penalty = GATES.root_lateral_penalty*abs(root.midpoint[1])
        if previous_width is not None:
            penalty += GATES.root_width_penalty*abs(math.log(width/previous_width))
        stack=[((start,),frozenset(),heading,distance,penalty,width,False)]
        while stack:
            ids,triangles,heading,length,penalty,width,reaches = stack.pop()
            here=gates[ids[-1]].midpoint
            reaches = reaches or math.dist(here,rear)>=lookahead
            if len(ids) >= GATES.min_path_gates and length-distance >= GATES.min_length_after_root_m:
                score = min(length,HORIZON) + GATES.gate_reward*len(ids) - penalty
                if not reaches:
                    if winner is None:
                        short_paths.append((group_end,score,ids))
                elif score>best_score:
                    consider(ids, score)
            if length>=HORIZON:
                continue
            for triangle,target in adjacent[ids[-1]]:
                if (triangle in triangles or target in ids
                    or (confirmed and not confirmed.issuperset(gates[target].cone_ids))):
                    continue
                key=ids[-1],target
                if key not in transitions:
                    gate=gates[target]
                    dx,dy=gate.midpoint-here
                    step=math.hypot(dx,dy)
                    next_heading=math.atan2(dy,dx)
                    transverse=abs(dx*gate.edge[1]-dy*gate.edge[0])/max(step,1e-10)
                    valid = (GATES.min_step_m <= step <= GATES.max_step_m
                             and abs(next_heading) <= GATES.max_heading_rad and transverse >= MIN_GATE_WIDTH
                             and transverse >= GATES.min_transverse_fraction*gate.width
                             and clear_segment(here,gate.midpoint,positions))
                    continuity=0.
                    if valid and len(previous)>1:
                        a=previous[:-1]; ab=previous[1:]-a
                        f=np.clip(np.sum((gate.midpoint-a)*ab,axis=1)/np.maximum(np.sum(ab*ab,axis=1),1e-10),0.,1.)
                        distance_to_prior = float(np.min(np.linalg.norm(a+f[:,None]*ab-gate.midpoint,axis=1)))
                        continuity = min(GATES.continuity_distance_cap_m, distance_to_prior)
                    transitions[key]=(valid,step,next_heading,transverse,continuity)
                valid,step,next_heading,transverse,continuity=transitions[key]
                bend=angle_error(heading,next_heading)
                # Alternating staggered gates generate larger midpoint turns in a
                # narrow passage. Normalize that small allowance by local
                # transverse width; broad openings retain the heading prior.
                narrow_allowance = GATES.narrow_bend_rad_per_m*(GATES.narrow_width_m-min(width,transverse))
                bend_allowance = GATES.bend_base_rad + max(0., min(GATES.narrow_bend_cap_rad, narrow_allowance))
                if not valid or bend > bend_allowance + GATES.bend_per_m*step:
                    continue
                edge = gates[target].edge
                prior_transverse = abs(math.cos(heading)*edge[1]-math.sin(heading)*edge[0])
                if len(ids)>1 and prior_transverse<GATES.min_prior_transverse_fraction*gates[target].width:
                    continue
                width_prior = previous_width if previous_width is not None else WIDTH
                cost = (GATES.bend_penalty*bend*bend + GATES.width_change_penalty*abs(math.log(transverse/width))
                        + GATES.continuity_penalty*step*continuity
                        + GATES.width_prior_penalty*step*abs(math.log(transverse/width_prior)))
                stack.append((ids+(target,),triangles|{triangle},next_heading,length+step,penalty+cost,transverse,reaches))
    if winner is None:
        # Only when every full-radius path fails, compare the measured endpoints.
        # Keep the same root-group priority, evidence checks and clearance checks.
        chosen_group = None
        for group,score,ids in short_paths:
            if chosen_group is not None and group != chosen_group:
                break
            if score>best_score and consider(ids, score):
                chosen_group = group
    return winner, info


def _steering_to(target_from_rear):
    curvature = 2*target_from_rear[1]/(target_from_rear@target_from_rear)
    return float(np.clip(math.atan(WHEELBASE*curvature),-MAX_STEERING,MAX_STEERING))


def pursuit(path, lookahead=LOOKAHEAD):
    """First forward intersection of the path with the rear-axle lookahead circle."""
    rear = np.asarray([REAR_X,0.])
    for start, end in zip(path, path[1:]):
        a = np.asarray(start)-rear
        d = np.asarray(end)-np.asarray(start)
        aa = d@d
        b = a@d
        disc = b*b-aa*(a@a-lookahead**2)
        if aa <= 1e-10 or disc < 0:
            continue
        t = (-b+math.sqrt(disc))/aa
        if 0 <= t <= 1:
            target = a+t*d
            if target[0] > PURSUIT.min_target_forward_m:
                return _steering_to(target), (rear+target).tolist()
    return 0., None


def preferred_pursuit(path, lookahead=LOOKAHEAD):
    """Use the circle intersection, or the forward endpoint of a path wholly inside it."""
    steer,target = pursuit(path, lookahead)
    if target is not None or len(path)<2:
        return steer,target
    rear = np.array([REAR_X, 0.])
    endpoint = np.asarray(path[-1])
    delta = endpoint-rear
    if delta[0] > PURSUIT.min_target_forward_m and all(math.dist(rear,p)<=lookahead for p in path):
        return _steering_to(delta),endpoint.tolist()
    return 0.,None


def path_preview(path):
    """Arc length and maximum unsigned circle curvature, sampled over the preview distance."""
    vertices = np.asarray(path,dtype=float)
    stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(vertices,axis=0),axis=1))]
    length = float(stations[-1])
    distance = min(SPEED_LIMITS.preview_distance_m,length)
    intervals = max(2,math.floor(distance/SPEED_LIMITS.preview_spacing_m))
    query = np.linspace(0.,distance,intervals+1)
    sampled = np.column_stack([np.interp(query,stations,vertices[:,i]) for i in range(2)])
    a,b = np.diff(sampled,axis=0)[:-1],np.diff(sampled,axis=0)[1:]
    cross = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    denominator = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1)
    curvature = np.divide(2.*np.abs(cross),denominator,out=np.zeros_like(cross),where=denominator>1e-12)
    return length,float(np.max(curvature))


# Visibility is short enough that missing a few frames is normal. Do not let
# cone estimates from one vanished boundary renew evidence for a bilateral corridor.
FRESH_ROW_S = ROWS.fresh_age_s


def bilateral_evidence(path, gates, cone_estimates, *, anchor_horizon, relaxed, previous_width, confirm_near=False):
    """Measure gate widths and retain side anchors near the current pursuit target."""
    by_id = {estimate.cone_id: estimate for estimate in cone_estimates}
    sides, fresh_left, fresh_right, widths = {}, set(), set(), []
    anchors = {}
    row_vertices = {1:[], -1:[]}
    first_gate_rows = {1:set(), -1:set()}
    for i,(u,v) in enumerate(gates,1):
        tangent = np.subtract(path[min(i+1,len(path)-1)],path[i-1])
        norm = math.hypot(*tangent)
        if norm < 1e-6:
            return None
        normal = np.array([-tangent[1],tangent[0]]) / norm
        cross_width = float((by_id[u].mean-by_id[v].mean) @ normal)
        left,right = (u,v) if cross_width>0 else (v,u)
        if sides.get(left,1)!=1 or sides.get(right,-1)!=-1:
            return None
        sides[left],sides[right] = 1,-1
        for side,point in ((1,left),(-1,right)):
            line = row_vertices[side]
            if line and line[-1] == point:
                continue
            if len(line)>=2 and math.dist(path[i],(REAR_X,0.))>anchor_horizon:
                prior_edge = by_id[line[-1]].mean-by_id[line[-2]].mean
                next_edge = by_id[point].mean-by_id[line[-1]].mean
                along = float(prior_edge@next_edge)
                cross = float(prior_edge[0]*next_edge[1]-prior_edge[1]*next_edge[0])
                if (abs(cross)>ROWS.far_deviation_m*math.hypot(*prior_edge)
                        and abs(math.atan2(cross,along))>ROWS.far_turn_rad):
                    return None
            line.append(point)
        # The far end of a plausible gate path can already belong to another
        # fold. It may guide this capture without labeling cones for future turns.
        if math.dist(path[i],(REAR_X,0.)) <= anchor_horizon:
            anchors[left],anchors[right] = 1,-1
        # A visible opening beyond a gap can have no nearby side anchors.
        # Independently confirmed points on both rows spanning its entrance
        # can corroborate a width change. A sharply oblique root cannot.
        if math.dist(path[i],path[1])<=ROWS.entrance_radius_m:
            for side,point in ((1,left),(-1,right)):
                if by_id[point].is_confirmed and by_id[point].unseen <= FRESH_ROW_S:
                    first_gate_rows[side].add(point)
        if by_id[left].unseen <= FRESH_ROW_S:
            fresh_left.add(left)
        if by_id[right].unseen <= FRESH_ROW_S:
            fresh_right.add(right)
        if by_id[left].unseen <= FRESH_ROW_S and by_id[right].unseen <= FRESH_ROW_S:
            widths.append(abs(cross_width))
    if min(len(fresh_left),len(fresh_right)) < ROWS.min_fresh_per_side or not widths:
        return None
    width = float(np.median(widths))
    if relaxed and previous_width is not None and abs(width-previous_width) > ROWS.width_jump_m:
        # A sudden change needs independent evidence on both nearby rows.
        # Far cones alone can imitate a narrower lane across a tight hairpin.
        near_count = min(len(fresh_left.intersection(anchors)),len(fresh_right.intersection(anchors)))
        if near_count < ROWS.width_jump_min_anchors_per_side:
            dx = path[1][0]-REAR_X
            if (abs(path[1][1]) > ROWS.entrance_max_lateral_per_m*dx
                    or min(map(len,first_gate_rows.values())) < ROWS.entrance_min_confirmed_per_side):
                return None
    if confirm_near and any(sum(by_id[i].is_confirmed and i in anchors for i in group)
                            < ROWS.transition_min_anchors_per_side for group in (fresh_left,fresh_right)):
        return None
    return anchors,width


def fitted_boundary(points):
    """Robust local quadratic in chord station; return fitted positions and headings."""
    station = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    fitted, angles = [], []
    window = BOUNDARY.fit_window_points
    for i,s in enumerate(station):
        start = max(0,min(i-window//2,len(points)-window))
        chosen = slice(start,min(len(points),start+window))
        u = station[chosen]-s
        design = np.column_stack((np.ones_like(u),u,u*u))
        coeff = np.linalg.lstsq(design,points[chosen],rcond=None)[0]
        if len(u)>3:
            residual = np.linalg.norm(points[chosen]-design@coeff,axis=1)
            scale = BOUNDARY.fit_residual_scale_m
            weights = np.sqrt(scale/np.maximum(scale,residual))
            coeff = np.linalg.lstsq(design*weights[:,None],points[chosen]*weights[:,None],rcond=None)[0]
        fitted.append(coeff[0])
        angles.append(math.atan2(coeff[1,1],coeff[1,0]))
    return np.asarray(fitted),np.asarray(angles)


def boundary_chains(cone_estimates):
    """Build a bounded set of longitudinal chains; a displaced cone may be skipped."""
    chains = []
    for j, estimate in enumerate(cone_estimates):
        x,y = estimate.mean
        options = [(0.,(j,),0.)] if x<=BOUNDARY.chain_start_max_x_m else []
        for i in range(j-1,-1,-1):
            dx,dy = estimate.mean - cone_estimates[i].mean
            if dx > BOUNDARY.chain_max_gap_m:
                break
            gap = math.hypot(dx,dy)
            heading = math.atan2(dy,dx)
            if (dx < BOUNDARY.chain_min_dx_m or not BOUNDARY.chain_min_gap_m <= gap <= BOUNDARY.chain_max_gap_m
                    or abs(heading) > BOUNDARY.chain_max_heading_rad):
                continue
            for score,ids,old_heading in chains[i]:
                bend = angle_error(heading,old_heading)
                max_bend = (BOUNDARY.chain_initial_bend_rad if len(ids)==1
                            else BOUNDARY.chain_bend_base_rad + BOUNDARY.chain_bend_rad_per_m*gap)
                if bend > max_bend:
                    continue
                # An extra independent cone helps, but a lateral excursion to
                # include a displaced one costs more than skipping that point.
                extended_score = (score + BOUNDARY.chain_point_reward + BOUNDARY.chain_gap_reward*gap
                                  - BOUNDARY.chain_bend_penalty*bend*bend)
                options.append((extended_score,ids+(j,),heading))
        options.sort(key=lambda c:c[0],reverse=True)
        chains.append(options[:BOUNDARY.chains_per_endpoint])
    candidates = [option for endings in chains for option in endings if len(option[1])>=BOUNDARY.min_chain_points]
    return sorted(candidates,key=lambda c:c[0],reverse=True)


def single_boundary(cone_estimates, sides, lookahead=LOOKAHEAD, *, offset=BOUNDARY.fixed_offset_m, previous=(),
                    allow_cold=False, require_confirmation=True, sweep_distance=None, rejected_sweeps=None):
    """Fit a measured row, then test both inward offsets against the vehicle and history."""
    sweep_distance = lookahead if sweep_distance is None else sweep_distance
    ordered = sorted(
        (estimate for estimate in cone_estimates
         if BOUNDARY.min_x_m <= estimate.mean[0] <= BOUNDARY.max_x_m
         and abs(estimate.mean[1]) < BOUNDARY.max_abs_y_m and estimate.unseen <= BOUNDARY.max_unseen_s),
        key=lambda estimate: estimate.mean[0],
    )
    rear = np.array([REAR_X,0.])
    obstacles = np.array([estimate.mean for estimate in cone_estimates])
    prior_target = preferred_pursuit(previous,lookahead)[1] if len(previous)>1 else None
    full_candidates, short_candidates = [], []
    for chain_score,indices,_ in boundary_chains(ordered):
        chain = [ordered[i] for i in indices]
        ids = [estimate.cone_id for estimate in chain]
        fresh = [estimate.cone_id for estimate in chain
                 if estimate.unseen <= FRESH_ROW_S and (estimate.is_confirmed or not require_confirmation)]
        anchors = [i for i in ids if i in sides]
        if (len(fresh) < BOUNDARY.min_fresh_points
                or (not anchors and (not allow_cold or len(fresh) < BOUNDARY.cold_min_fresh_points))):
            continue
        positions = np.array([estimate.mean for estimate in chain])
        if np.linalg.norm(positions[-1]-positions[0]) < BOUNDARY.min_span_m:
            continue
        fitted,heading = fitted_boundary(positions)
        normals = np.column_stack((-np.sin(heading),np.cos(heading)))
        # With no inherited cone IDs we assume a vehicle facing along the
        # corridor. The signed distance to the *near row tangent*, not the
        # sign of curvature or of far-away cones, determines its plausible side.
        separation = float((fitted[0]-rear)@normals[0])
        for side in (-1,1):
            if any(sides[i]!=side for i in anchors):
                continue
            if not anchors and not (BOUNDARY.cold_min_separation_m <= side*separation <= offset+BOUNDARY.cold_separation_extra_m
                                    and abs(heading[0]) <= BOUNDARY.cold_max_heading_rad):
                continue
            centers = fitted-side*offset*normals
            ahead = centers[centers[:,0]>REAR_X+BOUNDARY.min_ahead_of_rear_m]
            if (len(ahead)<BOUNDARY.min_ahead_points or ahead[0,0]>BOUNDARY.first_center_max_x_m
                    or np.any(np.diff(ahead[:,0])<=BOUNDARY.min_center_dx_m)):
                continue
            path = np.vstack((rear,ahead))
            steer,target = preferred_pursuit(path,lookahead)
            if target is None or not clear_pursuit_arc(steer,sweep_distance,obstacles,rejected_sweeps=rejected_sweeps):
                continue
            if not all(clear_segment(a,b,obstacles) for a,b in zip(path,path[1:])):
                continue
            deviation = abs(target[1]-(prior_target[1] if prior_target else 0.))
            # Rank coverage, fit and continuity before preferring a farther end.
            error = float(np.mean(np.linalg.norm(fitted-positions,axis=1)))
            score = (chain_score + BOUNDARY.anchor_reward*min(BOUNDARY.rewarded_anchor_cap,len(anchors))
                     - BOUNDARY.separation_penalty*abs(separation-side*offset)
                     - BOUNDARY.target_shift_penalty*deviation - BOUNDARY.fit_error_penalty*error)
            candidates = full_candidates if any(math.dist(rear,p)>=lookahead for p in ahead) else short_candidates
            candidates.append((score,steer,side,ids,anchors,fresh,fitted,heading,centers,path))
    candidates = full_candidates or short_candidates
    if not candidates:
        return None
    candidates.sort(key=lambda x:x[0],reverse=True)
    score,steer,side,ids,anchors,fresh,fitted,heading,centers,path = candidates[0]
    if any(c[2]!=side and (not allow_cold or (c[0]>score-BOUNDARY.ambiguous_score_gap
                                              and abs(c[1]-steer)>BOUNDARY.ambiguous_steering_gap_rad))
           for c in candidates[1:]):
        return None
    return dict(path=path.tolist(),boundary_side="left" if side>0 else "right",boundary_cone_ids=ids,
                side_anchor_ids=anchors,fresh_boundary_ids=fresh,boundary_source="history" if anchors else "cold_geometry",
                boundary_fit_points=fitted.tolist(),boundary_tangents_rad=heading.tolist(),inferred_centers=centers.tolist())


@dataclass
class SupportedPath:
    """Original landmarks and remaining vertices, expressed in the last capture's frame."""
    mode: str
    sides: dict
    anchors: dict
    vertices: np.ndarray
    age_s: float = 0.

    @classmethod
    def from_decision(cls, mode, sides, path, cone_estimates):
        anchors = {
            estimate.cone_id: estimate.mean.copy() for estimate in cone_estimates
            if estimate.cone_id in sides and estimate.is_confirmed
            and np.linalg.eigvalsh(estimate.covariance)[-1] <= PARAMS.continuation.max_sigma_m**2
        }
        if len(anchors) < 2 or len(anchors) != len(sides):
            return None
        return cls(mode, sides.copy(), anchors, np.array(path[1:], dtype=float))

    def follow(self, d, dt, speed, measurements, cone_estimates, lookahead, sweep_distance, *, rejected_sweeps=None):
        limits = PARAMS.continuation
        self.age_s += dt
        if self.age_s > limits.max_duration_s + 1e-10 or speed <= PARAMS.recovery.still_max_speed_m_per_s:
            return None
        r = rotation(-d[2])
        self.anchors = {i: r @ (xy-d[:2]) for i, xy in self.anchors.items()}
        self.vertices = (self.vertices-d[:2]) @ r.T
        forward = np.flatnonzero(self.vertices[:, 0] > REAR_X)
        if not len(forward):
            return None
        self.vertices = self.vertices[forward[0]:]
        rear = np.array([REAR_X, 0.])
        path = np.vstack((rear, self.vertices))
        current = {estimate.cone_id: estimate for estimate in cone_estimates}
        ids = sorted(self.anchors.keys() & measurements.keys() & current.keys())
        if len(ids) < 2 or (self.mode == "bilateral_delaunay" and {self.sides[i] for i in ids} != {-1, 1}):
            return None
        sigma = math.sqrt(max(np.linalg.eigvalsh(current[i].covariance)[-1] for i in ids))
        residual = max(math.dist(measurements[i], self.anchors[i]) for i in ids)
        if sigma > limits.max_sigma_m or residual > limits.max_residual_m:
            return None
        tau = dt + FOOTPRINT.command_transit_s
        brake = VEHICLE.brake_m_per_s2
        distance = math.dist(rear, path[-1])
        if speed*tau + speed**2/(2*brake) > distance:
            return None
        steer, target = preferred_pursuit(path, lookahead)
        positions = np.array([estimate.mean for estimate in cone_estimates])
        if (target is None or not clear_pursuit_arc(steer, sweep_distance, positions, rejected_sweeps=rejected_sweeps)
                or any(not clear_segment(a, b, positions) for a, b in zip(path, path[1:])
                       if np.linalg.norm(b-a) > 1e-9)):
            return None
        stop_limit = math.sqrt((brake*tau)**2 + 2*brake*distance) - brake*tau
        return dict(path=path.tolist(), path_mode="path_continuation", reason="supported_path_continuation",
                    continuation_age_s=self.age_s, continuation_source_mode=self.mode,
                    continuation_support_ids=sorted(self.anchors), continuation_current_ids=ids,
                    continuation_observations=[dict(cone_id=i, xy=measurements[i].tolist()) for i in ids],
                    continuation_max_sigma_m=sigma, continuation_match_residual_m=residual,
                    continuation_speed_limit_m_per_s=min(limits.max_speed_m_per_s, stop_limit))


class Policy:
    def __init__(self, speed_m_per_s=SPEED, adaptive=PARAMS.modes.adaptive, *,
                 offset_mode=PARAMS.modes.offset_mode, boundary_offset_m=BOUNDARY.fixed_offset_m,
                 max_motion_rates=None, continuation_enabled=PARAMS.continuation.enabled):
        if not math.isfinite(speed_m_per_s) or not 0 < speed_m_per_s <= VEHICLE.max_command_speed_m_per_s:
            raise ValueError(f"cruise speed must be in (0, {VEHICLE.max_command_speed_m_per_s:g}] m/s")
        self.speed_m_per_s = float(speed_m_per_s)
        self.max_motion_rates = max_motion_rates
        self.continuation_enabled = continuation_enabled
        self.adaptive = bool(adaptive)
        if offset_mode not in ("fixed","remembered"):
            raise ValueError("offset mode must be fixed or remembered")
        if not math.isfinite(boundary_offset_m) or boundary_offset_m<=0.:
            raise ValueError("boundary offset must be positive and finite")
        self.offset_mode = offset_mode
        self.default_offset = float(boundary_offset_m)
        self.next_cone_id = 1
        self.cone_estimates = []
        self.sides = {}
        self._clear_scene()

    def _clear_geometry(self):
        """Discard all cone and path evidence expressed in a previous chassis frame."""
        self.cone_estimates.clear()
        self.sides.clear()
        self.supported_path = None
        self.previous_path = np.empty((0, 2))
        self.previous_mode = "none"
        self.time_since_observation = math.inf

    def _clear_scene(self):
        """Forget the course after a discontinuity. Local cone IDs remain unique."""
        self._clear_geometry()
        self.remembered_width = None
        self.since_bilateral_s = self.since_bilateral_m = math.inf

    def accepts_delta(self, delta, dt):
        """Test one capture's SE(2) increment against this cone map's motion envelope."""
        d = np.asarray(delta, dtype=float)
        if d.shape != (3,) or not np.all(np.isfinite(d)) or not 0 < dt <= CONE_ESTIMATION.max_dt_s:
            return False
        distance, yaw = CONE_ESTIMATION.max_delta_m, CONE_ESTIMATION.max_delta_yaw_rad
        if self.max_motion_rates is not None:
            speed_m_per_s, yaw_rad_per_s = self.max_motion_rates
            distance = max(distance, speed_m_per_s * dt)
            yaw = max(yaw, yaw_rad_per_s * dt)
        return math.hypot(*d[:2]) <= distance and abs(d[2]) <= yaw

    @staticmethod
    def _motion_covariance(delta, supplied_covariance):
        """Use the VO model for an omitted covariance. Reject a supplied covariance outside its limits."""
        if supplied_covariance is None:
            length = math.hypot(*delta[:2])
            std_x = CONE_ESTIMATION.delta_x_std_base_m + CONE_ESTIMATION.delta_x_std_per_m * length
            std_y = CONE_ESTIMATION.delta_y_std_base_m + CONE_ESTIMATION.delta_y_std_per_m * length
            std_yaw = (CONE_ESTIMATION.delta_yaw_std_base_rad + CONE_ESTIMATION.delta_yaw_std_per_rad * abs(delta[2])
                       + CONE_ESTIMATION.delta_yaw_std_rad_per_m * length)
            return np.diag([std_x**2, std_y**2, std_yaw**2])
        covariance = np.asarray(supplied_covariance, dtype=float)
        if covariance.shape != (3, 3) or not np.all(np.isfinite(covariance)):
            return None
        if not np.allclose(covariance, covariance.T, atol=1e-9) or np.linalg.eigvalsh(covariance).min() < -1e-9:
            return None
        max_variances = [CONE_ESTIMATION.max_delta_xy_std_m**2, CONE_ESTIMATION.max_delta_xy_std_m**2,
                         CONE_ESTIMATION.max_delta_yaw_std_rad**2]
        if np.any(np.diag(covariance) > max_variances):
            return None
        return covariance

    def _update_cone_estimates(self, observations, delta, covariance, dt, *, save_matches):
        """Predict, associate and prune the map once. Return matched points and capture diagnostics."""
        for cone_estimate in self.cone_estimates:
            cone_estimate.mean, cone_estimate.covariance = predict(
                cone_estimate.mean, cone_estimate.covariance, delta, covariance)
            cone_estimate.unseen += dt
        observations_with_noise = []
        for point in observations:
            position = np.asarray(point, dtype=float)
            if (position.shape != (2,) or not np.all(np.isfinite(position))
                    or not CONE_ESTIMATION.observation_min_x_m <= position[0] <= CONE_ESTIMATION.observation_max_x_m
                    or abs(position[1]) > CONE_ESTIMATION.observation_max_abs_y_m):
                continue
            if any(np.linalg.norm(position - other) < CONE_ESTIMATION.duplicate_distance_m
                   for other, _ in observations_with_noise):
                continue
            observations_with_noise.append((position, observation_noise(*position)))

        predicted_cone_estimates = [
            (cone_estimate.mean, cone_estimate.covariance) for cone_estimate in self.cone_estimates
        ]
        pairs = associate(predicted_cone_estimates, observations_with_noise)
        measurements = {}
        for cone_estimate_index, observation_index in pairs:
            cone_estimate = self.cone_estimates[cone_estimate_index]
            position, noise = observations_with_noise[observation_index]
            if save_matches:
                measurements[cone_estimate.cone_id] = position
            gain = np.linalg.solve(cone_estimate.covariance + noise, cone_estimate.covariance.T).T
            cone_estimate.mean = cone_estimate.mean + gain @ (position - cone_estimate.mean)
            # Joseph form maintains symmetry and positive semidefiniteness.
            residual = np.eye(2) - gain
            cone_estimate.covariance = residual @ cone_estimate.covariance @ residual.T + gain @ noise @ gain.T
            cone_estimate.observation_count += 1
            cone_estimate.unseen = 0.

        matched_indices = {index for _, index in pairs}
        for index, (position, noise) in enumerate(observations_with_noise):
            if index not in matched_indices:
                self.cone_estimates.append(ConeEstimate(self.next_cone_id, position.copy(), noise.copy()))
                self.next_cone_id += 1
        self.cone_estimates = [
            cone_estimate for cone_estimate in self.cone_estimates
            if cone_estimate.unseen <= (CONE_ESTIMATION.confirmed_ttl_s if cone_estimate.is_confirmed
                                        else CONE_ESTIMATION.tentative_ttl_s)
            and CONE_ESTIMATION.cone_estimate_min_x_m <= cone_estimate.mean[0] <= CONE_ESTIMATION.cone_estimate_max_x_m
            and abs(cone_estimate.mean[1]) <= CONE_ESTIMATION.cone_estimate_max_abs_y_m
            and np.linalg.eigvalsh(cone_estimate.covariance).max() <= CONE_ESTIMATION.cone_estimate_max_std_m**2
        ]
        self.time_since_observation = 0. if observations_with_noise else self.time_since_observation + dt
        report = dict(
            matched_observation_count=len(pairs),
            new_cone_estimate_count=len(observations_with_noise) - len(pairs),
            accepted_observation_count=len(observations_with_noise),
            cone_estimates=[
                dict(cone_id=cone_estimate.cone_id, xy=cone_estimate.mean.tolist(),
                     covariance=cone_estimate.covariance.tolist(), observation_count=cone_estimate.observation_count,
                     unseen_s=cone_estimate.unseen)
                for cone_estimate in self.cone_estimates
            ],
        )
        return measurements, report

    def _driving_decision(self, reply, target, steer, sweep_distance):
        """Limit speed using the distance and curvature of the selected, reachable target."""
        path = reply["path"]
        lookahead = reply["preferred_lookahead_m"]
        speed = reply["speed_reference_m_per_s"]
        dt = reply["control_dt_s"]
        length, preview_curvature = path_preview(path)
        radius = math.dist((REAR_X, 0.), target)
        if math.isclose(radius, lookahead, rel_tol=0., abs_tol=1e-10):
            radius = lookahead  # The circle intersection is exact up to floating-point roundoff.
        pursuit_curvature = 2.*target[1]/radius**2
        # Preserve the nominal preview time when the last supported point lies closer.
        lookahead_limit = self.speed_m_per_s * min(1., radius/lookahead)
        target_limit = math.sqrt(SPEED_LIMITS.max_lateral_accel_m_per_s2 /
                                 max(abs(pursuit_curvature), SPEED_LIMITS.curvature_floor_per_m))
        command_speed = min(lookahead_limit, target_limit)
        if self.adaptive:
            curvature = max(preview_curvature,abs(pursuit_curvature),SPEED_LIMITS.curvature_floor_per_m)
            curve_limit = math.sqrt(SPEED_LIMITS.max_lateral_accel_m_per_s2/curvature)
            braking_distance = max(SPEED_LIMITS.min_braking_distance_m, length-SPEED_LIMITS.horizon_reserve_m)
            horizon_limit = math.sqrt(2*SPEED_LIMITS.horizon_brake_m_per_s2*braking_distance)
            accel_limit = speed+SPEED_LIMITS.max_accel_m_per_s2*dt
            command_speed = min(command_speed,curve_limit,horizon_limit,accel_limit)
            reply.update(curve_speed_limit_m_per_s=curve_limit,horizon_speed_limit_m_per_s=horizon_limit,
                         accel_speed_limit_m_per_s=accel_limit)
        if reply["path_mode"] == "path_continuation":
            command_speed = min(command_speed, reply["continuation_speed_limit_m_per_s"])
        else:
            reply["reason"] = "supported_gate_path" if reply["path_mode"]=="bilateral_delaunay" else "supported_boundary_row"
        reply.update(speed_m_per_s=command_speed,steering_rad=steer,target=target,state="driving",footprint_sweep_m=sweep_distance,
                     lookahead_m=radius, lookahead_speed_limit_m_per_s=lookahead_limit, target_speed_limit_m_per_s=target_limit,
                     path_length_m=length,preview_curvature_per_m=preview_curvature,
                     pursuit_curvature_per_m=pursuit_curvature)
        reply["cone_contact"]["selected_sweep"] = "clear"
        return reply

    def step(self, delta, observations, dt=CONE_ESTIMATION.default_dt_s, delta_cov=None, *, uncompensated_speed_m_per_s=None,
             estimation_only=False):
        """Update once per stereo/VO capture. delta=None denotes lost relative pose.

        Observations are a sequence of detected ground-plane (x,y) positions
        in this capture's base. Output speed and front road-wheel angle are in
        m/s and radians. The returned path and cone estimate covariances share that base.
        With odometry explicitly off, supply the previous commanded speed and
        only this capture's cone geometry is used. A manual display may request
        estimation_only to finish after updating the cone estimates.
        """
        offset = (self.remembered_width/2 if self.offset_mode=="remembered" and self.remembered_width is not None
                  else self.default_offset)
        rejected_sweeps = dict(possible_flange_brush=0, cone_center_in_footprint=0, clearance_uncertain=0)
        reply = dict(boundary_offset_mode=self.offset_mode,boundary_offset_m=offset,
                     cone_contact=dict(selected_sweep=None, rejected_sweeps=rejected_sweeps),
                     measured_width_m=None,remembered_width_m=self.remembered_width,speed_m_per_s=0., steering_rad=0., state="stopped", reason="", cone_estimates=[], path=[],
                     adaptive=self.adaptive, cruise_speed_m_per_s=self.speed_m_per_s, lookahead_m=LOOKAHEAD,
                     preferred_lookahead_m=LOOKAHEAD, lookahead_speed_limit_m_per_s=None, target_speed_limit_m_per_s=None,
                     preview_curvature_per_m=None, vo_speed_m_per_s=None, control_dt_s=dt,
                     path_length_m=None, pursuit_curvature_per_m=None, curve_speed_limit_m_per_s=None,
                     horizon_speed_limit_m_per_s=None, accel_speed_limit_m_per_s=None,
                     gate_cone_ids=[], path_mode="none", best_path_update_count=0, candidate_gate_count=0, triangle_count=0, target=None,
                     matched_observation_count=0, new_cone_estimate_count=0, accepted_observation_count=0)
        d = np.asarray(delta,dtype=float)
        uncompensated = uncompensated_speed_m_per_s is not None
        reply.update(ego_compensation=not uncompensated, speed_reference_m_per_s=None)
        if uncompensated:
            if (delta is not None or not math.isfinite(uncompensated_speed_m_per_s)
                    or not 0 <= uncompensated_speed_m_per_s <= VEHICLE.max_command_speed_m_per_s):
                raise ValueError("uncompensated mode requires no ego delta and a valid previous command")
            self._clear_geometry()
            d = np.zeros(3)
        covariance = self._motion_covariance(d, delta_cov) if self.accepts_delta(d, dt) else None
        if covariance is None:
            self._clear_scene()
            reply.update(remembered_width_m=None, boundary_offset_m=self.default_offset,
                         reason="missing_or_discontinuous_vo")
            return reply
        # VO reports the base midpoint. Move that displacement to the rear
        # axle, where bicycle-model speed and pure-pursuit curvature are defined.
        rear_dx = d[0]+REAR_X*(math.cos(d[2])-1.)
        rear_dy = d[1]+REAR_X*math.sin(d[2])
        speed = uncompensated_speed_m_per_s if uncompensated else math.hypot(rear_dx,rear_dy)/dt
        lookahead = LOOKAHEAD
        if self.adaptive:
            requested = PURSUIT.adaptive_min_lookahead_m + PURSUIT.adaptive_lookahead_time_s*speed
            lookahead = min(PURSUIT.adaptive_max_lookahead_m, max(PURSUIT.adaptive_min_lookahead_m, requested))
        reply.update(lookahead_m=lookahead, preferred_lookahead_m=lookahead,
                     vo_speed_m_per_s=None if uncompensated else speed, speed_reference_m_per_s=speed)
        prior = (self.previous_path-d[:2]) @ rotation(-d[2]).T
        continuation_active = self.continuation_enabled and not uncompensated and not estimation_only
        measurements, cone_estimate_report = self._update_cone_estimates(
            observations, d, covariance, dt, save_matches=continuation_active)
        reply.update(cone_estimate_report)
        if estimation_only:
            self.supported_path = None
            return reply
        self.since_bilateral_s += dt
        travel = speed*dt if uncompensated else math.hypot(*d[:2])
        self.since_bilateral_m += travel
        if self.time_since_observation > CONE_ESTIMATION.observation_timeout_s:
            self.supported_path = None
            self.previous_path = np.empty((0,2))
            reply["reason"] = "no_recent_cone_observations"
            return reply
        active_ids = {estimate.cone_id for estimate in self.cone_estimates}
        self.sides = {i:s for i,s in self.sides.items() if i in active_ids}
        local = [estimate for estimate in self.cone_estimates
                 if GATES.local_min_x_m < estimate.mean[0] < HORIZON + GATES.local_horizon_extension_m
                 and abs(estimate.mean[1]) < GATES.local_max_abs_y_m]
        anchor_horizon = lookahead + ROWS.anchor_extension_m
        # Sweep through one capture, command transit and braking at the plant's limit.
        # Include both measured speed and the fastest next speed the controller can request.
        next_speed = min(self.speed_m_per_s,speed+SPEED_LIMITS.max_accel_m_per_s2*dt) if self.adaptive else self.speed_m_per_s
        sweep_speed = max(speed,next_speed)
        sweep_distance = max(FOOTPRINT.min_sweep_m, sweep_speed*(dt+FOOTPRINT.command_transit_s)
                             + sweep_speed**2/(2*VEHICLE.brake_m_per_s2))
        winner, info = _search_gate_paths(
            local, prior, lookahead, previous_width=self.remembered_width,
            continuing_row=self.previous_mode=="single_boundary", sweep_distance=sweep_distance,
            prior_sides=self.sides if self.since_bilateral_s<=ROWS.side_memory_s else None, rejected_sweeps=rejected_sweeps)
        reply.update(info)
        steer,target = 0., None
        support_sides = {}
        if winner is not None:
            path,gates = winner.path, winner.gate_cone_ids
            steer,target = winner.steering, winner.target
            sides,width = winner.sides, winner.width
            self.sides.update(sides)
            support_sides = sides
            self.since_bilateral_s = self.since_bilateral_m = 0.
            alpha = -math.expm1(-dt/ROWS.width_memory_time_s)
            self.remembered_width = width if self.remembered_width is None else self.remembered_width+alpha*(width-self.remembered_width)
            reply.update(path=path,gate_cone_ids=gates,path_mode="bilateral_delaunay",measured_width_m=width,
                         remembered_width_m=self.remembered_width,side_anchor_horizon_m=anchor_horizon,
                         gate_search="unified",boundary_offset_m=self.remembered_width/2 if self.offset_mode=="remembered" else self.default_offset)
        else:
            continuation = single_boundary(local,self.sides,lookahead,offset=offset,previous=prior,allow_cold=True,
                                           require_confirmation=not uncompensated,
                                           sweep_distance=sweep_distance,rejected_sweeps=rejected_sweeps)
            if continuation:
                path = continuation["path"]
                steer,target = preferred_pursuit(path,lookahead)
                side = 1 if continuation["boundary_side"]=="left" else -1
                support_sides = {i:side for i in continuation["boundary_cone_ids"]}
                self.sides.update(support_sides)
                reply.update(continuation,path_mode="single_boundary",
                             since_bilateral_s=self.since_bilateral_s if math.isfinite(self.since_bilateral_s) else None,
                             since_bilateral_m=self.since_bilateral_m if math.isfinite(self.since_bilateral_m) else None)
        if continuation_active and target is not None:
            self.supported_path = SupportedPath.from_decision(reply["path_mode"], support_sides, path, self.cone_estimates)
        elif continuation_active and self.supported_path is not None:
            bridge = self.supported_path.follow(d, dt, speed, measurements, self.cone_estimates, lookahead, sweep_distance,
                                                rejected_sweeps=rejected_sweeps)
            if bridge is not None:
                reply.update(bridge)
                path = bridge["path"]
                steer, target = preferred_pursuit(path, lookahead)
        else:
            self.supported_path = None
        if target is None:
            self.supported_path = None
            self.previous_path = np.empty((0,2))
            reply["reason"] = "insufficient_forward_corridor"
            return reply
        if reply["path_mode"] != "path_continuation":
            self.previous_mode = reply["path_mode"]
        self.previous_path = np.asarray(path)
        return self._driving_decision(reply, target, steer, sweep_distance)
