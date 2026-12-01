# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Predict the bearing to a curvature-biased pure-pursuit point in base (forward, left)."""
from bisect import bisect_right
import math

from .policy_parameters import PARAMS


def _nearest_station(path, stations, point):
    """Arc length of the closest point on the polyline (first visit wins a tie)."""
    best_error, best_station = math.inf, 0.
    for i, ((x, y), (end_x, end_y)) in enumerate(zip(path, path[1:])):
        length = stations[i+1] - stations[i]
        if length <= 0.:
            continue
        tx, ty = (end_x-x)/length, (end_y-y)/length
        dx, dy = point[0]-x, point[1]-y
        along = max(0., min(length, dx*tx + dy*ty))
        error = math.hypot(dx-along*tx, dy-along*ty)
        if error < best_error:
            best_error, best_station = error, stations[i]+along
    return best_station


def _sample(path, stations, s):
    i = bisect_right(stations, s) - 1
    if i >= len(path)-1:
        return path[-1]
    f = (s-stations[i])/(stations[i+1]-stations[i])
    x, y = path[i]
    return x+f*(path[i+1][0]-x), y+f*(path[i+1][1]-y)


def _local_frame(path, stations, s):
    # Shift the three-point window at the ends, shrinking it only on short paths.
    h = min(PARAMS.pan.curvature_sample_m, stations[-1]/2)
    mid = max(h, min(s, stations[-1]-h))
    a, b, c = (_sample(path, stations, q) for q in (mid-h, mid, mid+h))
    ux, uy = b[0]-a[0], b[1]-a[1]
    vx, vy = c[0]-b[0], c[1]-b[1]
    denominator = math.hypot(ux, uy)*math.hypot(vx, vy)*math.dist(a, c)
    kappa = 2*(ux*vy-uy*vx)/denominator if denominator > 1e-12 else 0.
    # Derivative of the local quadratic interpolant at s, including one-sided endpoints.
    f = (s-mid)/h
    tx, ty = (.5-f)*ux+(.5+f)*vx, (.5-f)*uy+(.5+f)*vy
    norm = math.hypot(tx, ty)
    if norm <= 1e-12:
        tx, ty = (ux, uy) if math.hypot(ux, uy) >= math.hypot(vx, vy) else (vx, vy)
        norm = math.hypot(tx, ty)
    return ((tx/norm, ty/norm) if norm else (1., 0.)), kappa


def _inside_candidates(decision, path, stations, station, side):
    """Yield selected inner cones and their transverse gate widths, if measured."""
    radius = PARAMS.pan.boundary_support_radius_m
    cone_estimates = {estimate["cone_id"]: estimate for estimate in decision.get("cone_estimates", ())}
    if decision.get("path_mode") == "bilateral_delaunay":
        for i, (u, v) in enumerate(decision.get("gate_cone_ids", ()), 1):
            if i >= len(path) or abs(stations[i]-station) > radius or u not in cone_estimates or v not in cone_estimates:
                continue
            # Classify the gate's two endpoints using the planner's local travel direction.
            x, y = path[i-1]
            ex, ey = path[min(i+1, len(path)-1)]
            dx, dy = ex-x, ey-y
            ax, ay = cone_estimates[u]["xy"]
            bx, by = cone_estimates[v]["xy"]
            across = dx*(ay-by) - dy*(ax-bx)
            if across:
                inner = cone_estimates[u if side*across > 0. else v]
                yield inner, (ax-bx, ay-by)
    elif (decision.get("path_mode") == "single_boundary"
          and decision.get("boundary_side") == ("left" if side > 0 else "right")):
        centers = decision.get("inferred_centers", ())
        for i, cone_id in enumerate(decision.get("boundary_cone_ids", ())):
            cone_estimate = cone_estimates.get(cone_id)
            if (cone_estimate is None
                    or cone_estimate["observation_count"] < PARAMS.cone_estimation.min_confirmed_observation_count):
                continue
            # The row fitter supplies one inferred center per selected cone estimate, including
            # any centers behind the rear axle that it omitted from the driving path.
            center = centers[i] if i < len(centers) else cone_estimate["xy"]
            if abs(_nearest_station(path, stations, center)-station) <= radius:
                yield cone_estimate, None


def _offset_cap(decision, path, stations, station, target, tangent, curvature):
    fraction = PARAMS.pan.max_lateral_width_fraction
    width = decision.get("remembered_width_m")
    if width is not None and math.isfinite(width) and width > 0.:
        cap, source = fraction*width, "remembered"
    else:
        cap, source = fraction*PARAMS.gates.nominal_width_m, "nominal"
    selected_id, best_distance = None, math.inf
    if curvature:
        side = 1 if curvature > 0. else -1
        tx, ty = tangent
        for cone_estimate, edge in _inside_candidates(decision, path, stations, station, side):
            if not 0. <= cone_estimate["unseen_s"] <= PARAMS.row_evidence.fresh_age_s:
                continue
            dx, dy = cone_estimate["xy"][0]-target[0], cone_estimate["xy"][1]-target[1]
            # Choose the cone closest along travel to the normal cross-section at the
            # target. On a skewed gate the Euclidean cone range overstates the width.
            distance = abs(dx*tx + dy*ty)
            inward = side*(tx*dy-ty*dx)
            if inward <= 0. or distance > PARAMS.pan.boundary_support_radius_m:
                continue
            full_width = abs(tx*edge[1]-ty*edge[0]) if edge else 2*inward
            limit = min(inward, fraction*full_width)
            if (distance, limit) < (best_distance, cap):
                selected_id, best_distance, cap = cone_estimate["cone_id"], distance, limit
                source = "gate" if edge else "row"
    return cap, source, selected_id


def pursuit_gaze(decision, ego_delta, pivot_xy):
    """Return the bearing at the next exposure, plus JSON-safe base-frame diagnostics.

    ego_delta is the accepted chassis increment (dx, dy, yaw) in the previous
    base. Assuming it repeats once, a world-fixed point moves by its inverse.
    """
    path, wheel_target = decision.get("path", ()), decision.get("target")
    if wheel_target is None or len(wheel_target) != 2 or not all(map(math.isfinite, wheel_target)) or len(path) < 2:
        return None, {}
    stations = [0.]
    for start, end in zip(path, path[1:]):
        stations.append(stations[-1]+math.dist(start, end))
    if not math.isfinite(stations[-1]) or stations[-1] <= 1e-9:
        return None, {}
    rear = (-PARAMS.vehicle.wheelbase_m/2, 0.)
    requested = PARAMS.pan.pursuit_preview_radius_m
    if requested == 0.:
        target, target_source = wheel_target, "wheel_target"
        requested = decision.get("lookahead_m", math.dist(rear, wheel_target))
    elif all(math.dist(rear, vertex) < requested for vertex in path):
        # A circle containing every vertex also contains every segment.
        target, target_source = path[-1], "supported_endpoint"
    else:
        # Only independent gaze needs the numerical planner dependency. The runner
        # imports pan rules before entering the controller's SciPy environment.
        from .policy import pursuit
        _, target = pursuit(path, requested)
        target_source = "circle_intersection"
        if target is None:
            target, target_source = wheel_target, "wheel_target_fallback"
    station = _nearest_station(path, stations, target)
    tangent, curvature = _local_frame(path, stations, station)
    cap, source, cone = _offset_cap(decision, path, stations, station, target, tangent, curvature)
    offset = max(-cap, min(cap, PARAMS.pan.curvature_gain_m2*curvature))
    x, y = target[0]-offset*tangent[1], target[1]+offset*tangent[0]
    offset_target = [x, y]
    try:
        predict = len(ego_delta) == 3 and all(map(math.isfinite, ego_delta))
    except TypeError:
        predict = False
    if predict:
        dx, dy, yaw = ego_delta
        co, si = math.cos(yaw), math.sin(yaw)
        x, y = co*(x-dx)+si*(y-dy), -si*(x-dx)+co*(y-dy)
    info = dict(pursuit_target_xy=list(wheel_target), preview_target_xy=list(target),
                preview_requested_radius_m=requested, preview_actual_radius_m=math.dist(rear, target),
                preview_target_source=target_source, tangent_xy=list(tangent), curvature_per_m=curvature,
                lateral_offset_m=offset, offset_cap_m=cap, cap_source=source, boundary_cone_id=cone,
                offset_target_xy=offset_target, predicted_target_xy=[x, y], prediction_applied=predict)
    dx = x-pivot_xy[0]
    return (math.atan2(y-pivot_xy[1], dx) if dx > PARAMS.pan.min_forward_m else None), info
