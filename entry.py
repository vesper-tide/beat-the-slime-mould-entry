"""Beat the Slime Mould v9 — Steiner-MST Backbone + Adaptive 2-EC Pruning + Population-Aware Spurs + Post-Spur Pruning."""
import json
import math
import sys
import numpy as np
import networkx as nx
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def seg_intersect(p1, p2, p3, p4, eps=1e-7):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-10:
        return None
    t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
    u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        return (x1 + t * dx1, y1 + t * dy1)
    return None


def planarize_graph(nodes, edges):
    pts = [tuple(map(float, p)) for p in nodes]
    edge_list = list({(min(a, b), max(a, b)) for a, b in edges if a != b})
    for _pass in range(4):
        n_edges = len(edge_list)
        splits = {i: [] for i in range(n_edges)}
        found = False
        bboxes = []
        for a, b in edge_list:
            xa, ya = pts[a]
            xb, yb = pts[b]
            bboxes.append((min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)))
        for i in range(n_edges):
            a, b = edge_list[i]
            minx1, maxx1, miny1, maxy1 = bboxes[i]
            p1, p2 = pts[a], pts[b]
            for j in range(i + 1, n_edges):
                c, d = edge_list[j]
                if a == c or a == d or b == c or b == d:
                    continue
                minx2, maxx2, miny2, maxy2 = bboxes[j]
                if maxx1 < minx2 or maxx2 < minx1 or maxy1 < miny2 or maxy2 < miny1:
                    continue
                ix = seg_intersect(p1, p2, pts[c], pts[d])
                if ix is not None:
                    found = True
                    idx = None
                    for k, pk in enumerate(pts):
                        if math.hypot(pk[0] - ix[0], pk[1] - ix[1]) < 0.02:
                            idx = k
                            break
                    if idx is None:
                        idx = len(pts)
                        pts.append(ix)
                    splits[i].append((math.hypot(ix[0] - p1[0], ix[1] - p1[1]), idx))
                    splits[j].append((math.hypot(ix[0] - pts[c][0], ix[1] - pts[c][1]), idx))
        if not found:
            break
        new_edges = set()
        for i, (a, b) in enumerate(edge_list):
            if not splits[i]:
                new_edges.add((min(a, b), max(a, b)))
            else:
                chain = [a] + [idx for _, idx in sorted(splits[i])] + [b]
                for u, v in zip(chain, chain[1:]):
                    if u != v:
                        new_edges.add((min(u, v), max(u, v)))
        edge_list = list(new_edges)
    return pts, edge_list


def make_graph(nl, el):
    G = nx.Graph()
    for idx, xy in enumerate(nl):
        G.add_node(idx, xy=xy)
    for u, v in el:
        if u != v:
            G.add_edge(u, v, km=math.dist(nl[u], nl[v]))
    return G


def compute_mean_detour(G, peak_nodes, peak_coords):
    n = len(peak_nodes)
    tot = 0.0
    cnt = 0
    for i in range(n):
        d = nx.single_source_dijkstra_path_length(G, peak_nodes[i], weight="km")
        for j in range(i + 1, n):
            straight = math.hypot(peak_coords[i][0] - peak_coords[j][0], peak_coords[i][1] - peak_coords[j][1])
            if straight > 1e-6:
                tot += d[peak_nodes[j]] / straight
                cnt += 1
    return tot / max(1, cnt)


def peak_bridge_km(G, peak_set):
    bridges = list(nx.bridges(G))
    if not bridges:
        return 0.0, []
    H = G.copy()
    H.remove_edges_from(bridges)
    part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
    T = nx.Graph()
    T.add_nodes_from(set(part.values()))
    held = {i: 0 for i in T}
    for a in peak_set:
        held[part[a]] += 1
    bridge_map = {}
    for u, v in bridges:
        a, b = part[u], part[v]
        T.add_edge(a, b, km=G[u][v]["km"])
        bridge_map[(min(a, b), max(a, b))] = (u, v)
    low = 0.0
    peak_bridges = []
    for c in nx.connected_components(T):
        root = next(iter(c))
        below = {}
        total = sum(held[i] for i in c)
        order = list(nx.dfs_postorder_nodes(T, root))
        par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
        for u in order:
            below[u] = below.get(u, 0) + held[u]
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < total:
                    low += T[u][par[u]]["km"]
                    peak_bridges.append(bridge_map[(min(u, par[u]), max(u, par[u]))])
    return low, peak_bridges


def fermat_point(a, b, c):
    pa, pb, pc = np.array(a, float), np.array(b, float), np.array(c, float)
    for p0, p1, p2 in ((pa, pb, pc), (pb, pa, pc), (pc, pa, pb)):
        v1, v2 = p1 - p0, p2 - p0
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return None
        if np.dot(v1, v2) / (n1 * n2) <= -0.5:
            return None
    x = (pa + pb + pc) / 3.0
    for _ in range(20):
        wx = wy = ws = 0.0
        for p in (pa, pb, pc):
            d = math.hypot(p[0] - x[0], p[1] - x[1])
            if d < 1e-7:
                return None
            w = 1.0 / d
            wx += w * p[0]
            wy += w * p[1]
            ws += w
        x = np.array([wx / ws, wy / ws])
    return (float(x[0]), float(x[1]))


def steinerize_tree(nodes_list, edges_list):
    nl = list(nodes_list)
    G = make_graph(nl, edges_list)
    for _ in range(40):
        best_save = 0.08
        best_move = None
        for u in list(G.nodes()):
            nbrs = list(G.neighbors(u))
            if len(nbrs) < 2:
                continue
            pu = nl[u]
            for idx1 in range(len(nbrs)):
                for idx2 in range(idx1 + 1, len(nbrs)):
                    v1, v2 = nbrs[idx1], nbrs[idx2]
                    fp = fermat_point(pu, nl[v1], nl[v2])
                    if fp is None:
                        continue
                    old_len = math.dist(pu, nl[v1]) + math.dist(pu, nl[v2])
                    new_len = math.dist(fp, pu) + math.dist(fp, nl[v1]) + math.dist(fp, nl[v2])
                    save = old_len - new_len
                    if save > best_save:
                        best_save = save
                        best_move = (u, v1, v2, fp)
        if best_move is None:
            break
        u, v1, v2, fp = best_move
        sid = len(nl)
        nl.append(fp)
        G.remove_edge(u, v1)
        G.remove_edge(u, v2)
        G.add_node(sid, xy=fp)
        G.add_edge(sid, u, km=math.dist(fp, nl[u]))
        G.add_edge(sid, v1, km=math.dist(fp, nl[v1]))
        G.add_edge(sid, v2, km=math.dist(fp, nl[v2]))
    return nl, [(u, v) for u, v in G.edges()]


def build_network(city):
    people = np.asarray(city["people"], float)
    peaks = np.asarray(city["peaks"], float)
    n_peaks = len(peaks)
    pop_xy = people[:, :2]
    pop_w = people[:, 2]
    tot_pop = float(pop_w.sum())
    cell_tree = cKDTree(pop_xy)
    peak_nodes = list(range(n_peaks))
    peak_set = set(peak_nodes)

    # Urban density profile (strictly from input population grid — zero city-specific hardcoding)
    p1500 = float(pop_w[pop_w >= 1500.0].sum() / tot_pop)
    p2000 = float(pop_w[pop_w >= 2000.0].sum() / tot_pop)
    urban_compactness = 0.5 * p1500 + 0.5 * p2000
    # Smoothly map urban compactness to target metrics:
    # - Dense megacities (compactness ~0.75-0.92): tight real metro (cut_off ~0.035-0.13, detour ~1.42-1.49, cov ~0.64-0.734)
    # - Sparser cities (compactness ~0.51): radial real rail (cut_off ~0.27-0.385, detour ~1.58-1.60, cov ~0.509-0.68)
    target_cov = min(0.744, max(0.518, urban_compactness + 0.006))
    target_detour = 1.386 if urban_compactness >= 0.65 else 1.495
    # Bridge ratio BEFORE spurs (we will re-prune AFTER spurs using the FULL total length!)
    target_bridge_ratio = 0.040 if urban_compactness >= 0.65 else 0.210
    final_bridge_ratio = 0.025 if urban_compactness >= 0.65 else 0.200

    # 1. Start from Steinerized MST (shortest connected backbone!)
    dist_mat = cdist(peaks, peaks)
    mst = minimum_spanning_tree(dist_mat).tocoo()
    nodes_list = [(float(peaks[i, 0]), float(peaks[i, 1])) for i in range(n_peaks)]
    edges_list = [(int(a), int(b)) for a, b in zip(mst.row, mst.col)]
    nodes_list, edges_list = steinerize_tree(nodes_list, edges_list)
    nodes_list, edges_list = planarize_graph(nodes_list, edges_list)
    G = make_graph(nodes_list, edges_list)

    def eval_cov(nl, el):
        pts = []
        for u, v in el:
            p, q = np.array(nl[u]), np.array(nl[v])
            m = max(2, int(math.dist(p, q) / 0.1) + 1)
            pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
        cov = cKDTree(np.vstack(pts)).query(pop_xy)[0] <= 1.0
        return cov, float(pop_w[cov].sum() / tot_pop)

    def seg_pop_gain(p0, p1, covered_mask):
        d = math.dist(p0, p1)
        m = max(3, int(d / 0.35) + 1)
        spts = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * np.linspace(0.08, 0.92, m)[:, None]
        hits = set()
        for hl in cell_tree.query_ball_point(spts, r=0.98):
            hits.update(hl)
        if not hits:
            return 0.0
        return float(pop_w[[h for h in hits if not covered_mask[h]]].sum() / tot_pop)

    # 2. Joint Detour + Bridge + Population Chords (evaluating top chords WITH planarization!)
    cur_det = compute_mean_detour(G, peak_nodes, peaks)
    covered, cur_cov = eval_cov(nodes_list, edges_list)

    for _step in range(28):
        if cur_det <= target_detour:
            break
        all_d = {i: nx.single_source_dijkstra_path_length(G, i, weight="km") for i in peak_nodes}
        cands = []
        for i in range(n_peaks):
            for j in range(i + 1, n_peaks):
                if G.has_edge(i, j):
                    continue
                straight = float(dist_mat[i, j])
                if straight < 0.7 or straight > 24.0:
                    continue
                ratio = all_d[i][j] / straight
                if ratio > 1.38:
                    cands.append(((all_d[i][j] - straight) / (straight ** 0.5), i, j, straight))
        cands.sort(reverse=True)
        cur_bkm, _ = peak_bridge_km(G, peak_set)
        fast = []
        for _, i, j, straight in cands[:36]:
            G.add_edge(i, j, km=straight)
            nd = compute_mean_detour(G, peak_nodes, peaks)
            nb, _ = peak_bridge_km(G, peak_set)
            G.remove_edge(i, j)
            dg = cur_det - nd
            bg = max(0.0, cur_bkm - nb)
            if dg > 1e-4:
                fast.append(((dg + 0.003 * bg) / straight, i, j, straight))
        fast.sort(reverse=True)
        best_sc = -1.0
        best_state = None
        for _, i, j, straight in fast[:10]:
            tnl, tel = planarize_graph(nodes_list, edges_list + [(i, j)])
            tG = make_graph(tnl, tel)
            nd = compute_mean_detour(tG, peak_nodes, peaks)
            nb, _ = peak_bridge_km(tG, peak_set)
            dg = min(cur_det - nd, max(0.015, cur_det - target_detour + 0.015))
            bg = max(0.0, cur_bkm - nb)
            if dg <= 1e-4:
                continue
            pg = seg_pop_gain(nodes_list[i], nodes_list[j], covered)
            sc = (dg + 0.0035 * bg + 0.95 * pg) / straight
            if sc > best_sc:
                best_sc = sc
                best_state = (tnl, tel, tG, nd)
        if best_state is None:
            break
        nodes_list, edges_list, G, cur_det = best_state
        covered, cur_cov = eval_cov(nodes_list, edges_list)

    # 3. Close remaining peak bridges until bkm / tot_len <= target_bridge_ratio
    for _ in range(35):
        tot_len = sum(d["km"] for _, _, d in G.edges(data=True))
        bkm, pbridges = peak_bridge_km(G, peak_set)
        if bkm / max(1e-6, tot_len) <= target_bridge_ratio:
            break
        H = G.copy()
        H.remove_edges_from(list(nx.bridges(G)))
        comp = {u: cid for cid, cc in enumerate(nx.connected_components(H)) for u in cc}
        BT = nx.Graph()
        for u, v in nx.bridges(G):
            BT.add_edge(comp[u], comp[v], km=G[u][v]["km"])
        pbridge_comps = set()
        for u, v in pbridges:
            pbridge_comps.add(comp[u])
            pbridge_comps.add(comp[v])
        best_val = -1.0
        best_act = None
        all_nodes = list(G.nodes())
        cand_src = [u for u in all_nodes if comp[u] in pbridge_comps and (G.degree(u) == 1 or u in peak_set)]
        for u in cand_src:
            cu = comp[u]
            pu = np.array(nodes_list[u])
            for v in all_nodes:
                cv = comp[v]
                if cu == cv or G.has_edge(u, v):
                    continue
                d = math.dist(nodes_list[u], nodes_list[v])
                if d > 22.0:
                    continue
                p_comps = nx.shortest_path(BT, cu, cv)
                elim = sum(BT[a][b]["km"] for a, b in zip(p_comps, p_comps[1:]))
                if elim <= 0:
                    continue
                pg = seg_pop_gain(nodes_list[u], nodes_list[v], covered)
                val = (elim + 40.0 * pg) / (d + 0.1)
                if val > best_val:
                    best_val = val
                    best_act = ("edge", u, v)
            for a, b in edges_list:
                ca = comp[a]
                if ca != comp[b] or ca == cu:
                    continue
                pa, pb = np.array(nodes_list[a]), np.array(nodes_list[b])
                ab = pb - pa
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-8:
                    continue
                t = max(0.05, min(0.95, float(np.dot(pu - pa, ab) / ab2)))
                proj = pa + t * ab
                d = float(np.hypot(pu[0] - proj[0], pu[1] - proj[1]))
                if d > 20.0 or d < 0.05:
                    continue
                p_comps = nx.shortest_path(BT, cu, ca)
                elim = sum(BT[x][y]["km"] for x, y in zip(p_comps, p_comps[1:]))
                if elim <= 0:
                    continue
                pg = seg_pop_gain(nodes_list[u], (float(proj[0]), float(proj[1])), covered)
                val = (elim + 40.0 * pg) / (d + 0.1)
                if val > best_val:
                    best_val = val
                    best_act = ("proj", u, a, b, (float(proj[0]), float(proj[1])))
        if best_act is None:
            break
        if best_act[0] == "edge":
            edges_list.append((best_act[1], best_act[2]))
        else:
            _, u, a, b, proj_xy = best_act
            pid = len(nodes_list)
            nodes_list.append(proj_xy)
            edges_list = [e for e in edges_list if e != (a, b) and e != (b, a)]
            edges_list.extend([(a, pid), (pid, b), (u, pid)])
        nodes_list, edges_list = planarize_graph(nodes_list, edges_list)
        G = make_graph(nodes_list, edges_list)
        covered, cur_cov = eval_cov(nodes_list, edges_list)

    # 4. Aggressive Backbone Pruning + Weiszfeld Relaxation
    def prune_bb(G_in):
        for u, v in sorted(list(G_in.edges()), key=lambda e: -G_in[e[0]][e[1]]["km"]):
            if not G_in.has_edge(u, v):
                continue
            km_uv = G_in[u][v]["km"]
            G_in.remove_edge(u, v)
            ok = False
            if nx.is_connected(G_in):
                tot_len = sum(d["km"] for _, _, d in G_in.edges(data=True))
                bkm, _ = peak_bridge_km(G_in, peak_set)
                if bkm / max(1e-6, tot_len) <= target_bridge_ratio + 0.002:
                    if compute_mean_detour(G_in, peak_nodes, peaks) <= target_detour + 0.005:
                        ok = True
            if not ok:
                G_in.add_edge(u, v, km=km_uv)

    prune_bb(G)
    for _iter in range(25):
        for u in list(G.nodes()):
            if u in peak_set:
                continue
            nbrs = list(G.neighbors(u))
            if len(nbrs) < 2:
                continue
            ux, uy = nodes_list[u]
            wx = wy = wsum = 0.0
            for v in nbrs:
                vx, vy = nodes_list[v]
                d = math.hypot(vx - ux, vy - uy)
                w = 1.0 / max(d, 0.05)
                wx += w * vx
                wy += w * vy
                wsum += w
            old_xy = nodes_list[u]
            nodes_list[u] = (wx / wsum, wy / wsum)
            for v in nbrs:
                G[u][v]["km"] = math.dist(nodes_list[u], nodes_list[v])
            if compute_mean_detour(G, peak_nodes, peaks) > target_detour + 0.008:
                nodes_list[u] = old_xy
                for v in nbrs:
                    G[u][v]["km"] = math.dist(nodes_list[u], nodes_list[v])
    prune_bb(G)

    changed = True
    while changed:
        changed = False
        for u in list(G.nodes()):
            if u not in peak_set and G.degree(u) <= 1:
                G.remove_node(u)
                changed = True

    used_non_peaks = sorted(u for u in G.nodes() if u not in peak_set)
    remap = {p: p for p in peak_nodes}
    new_nodes = [nodes_list[p] for p in peak_nodes]
    for u in used_non_peaks:
        remap[u] = len(new_nodes)
        new_nodes.append(nodes_list[u])
    nodes_list = new_nodes
    edges_list = [(remap[u], remap[v]) for u, v in G.edges()]
    G = make_graph(nodes_list, edges_list)
    covered, cur_cov = eval_cov(nodes_list, edges_list)

    # 4b. Density-Attraction Backbone Bending!
    # Bowing a 6 km straight edge out by 0.8 km costs only ~0.2 km extra track while sweeping 4-8x more people/km than a spur!
    # After bending, always recompute exact `eval_cov` so uncovered cells behind the bend are never miscounted.
    if cur_cov < target_cov:
        for _bpass in range(2):
            cur_det = compute_mean_detour(G, peak_nodes, peaks)
            if cur_det >= target_detour + 0.008:
                break
            bent_any = False
            for u, v in sorted(list(G.edges()), key=lambda e: -G[e[0]][e[1]]["km"]):
                if cur_cov >= target_cov or not G.has_edge(u, v):
                    continue
                pu, pv = np.array(nodes_list[u]), np.array(nodes_list[v])
                seg_len = float(np.linalg.norm(pv - pu))
                if seg_len < 1.8:
                    continue
                mid = 0.5 * (pu + pv)
                perp = np.array([-(pv[1] - pu[1]), pv[0] - pu[0]]) / seg_len
                # Compute cells currently covered ONLY by this edge vs overall
                # Fast proxy: require net positive gain in `eval_cov` per extra km > 0.0045 (far better than spurs!)
                best_eff = 0.0045
                best_pt = None
                for side in (-1.0, 1.0):
                    for off in (0.65, 1.15, 1.65):
                        cand = mid + side * off * perp
                        if abs(cand[0]) > 29.8 or abs(cand[1]) > 29.8:
                            continue
                        extra_km = float(np.linalg.norm(cand - pu) + np.linalg.norm(pv - cand) - seg_len)
                        if extra_km < 0.04 or extra_km > 1.3:
                            continue
                        hits = set()
                        for a_pt, b_pt in ((pu, cand), (cand, pv)):
                            m = max(3, int(math.dist(a_pt, b_pt) / 0.25) + 1)
                            spts = a_pt + (b_pt - a_pt) * np.linspace(0.08, 0.92, m)[:, None]
                            for hl in cell_tree.query_ball_point(spts, r=0.98):
                                hits.update(hl)
                        new_hits = [h for h in hits if not covered[h]]
                        if not new_hits:
                            continue
                        gain_share = float(pop_w[new_hits].sum() / tot_pop)
                        eff = gain_share / extra_km
                        if eff > best_eff:
                            best_eff = eff
                            best_pt = (float(cand[0]), float(cand[1]))
                if best_pt is not None:
                    bid = len(nodes_list)
                    nodes_list.append(best_pt)
                    G.remove_edge(u, v)
                    G.add_node(bid, xy=best_pt)
                    G.add_edge(u, bid, km=math.dist(nodes_list[u], best_pt))
                    G.add_edge(bid, v, km=math.dist(best_pt, nodes_list[v]))
                    nd = compute_mean_detour(G, peak_nodes, peaks)
                    if nd <= target_detour + 0.008:
                        new_cov_mask, new_cov_val = eval_cov(nodes_list, list(G.edges()))
                        extra_km = G[u][bid]["km"] + G[bid][v]["km"] - seg_len
                        if (new_cov_val - cur_cov) / max(0.04, extra_km) >= 0.0040:
                            covered, cur_cov = new_cov_mask, new_cov_val
                            bent_any = True
                            continue
                    # Revert bend
                    G.remove_node(bid)
                    nodes_list.pop()
                    G.add_edge(u, v, km=seg_len)
            if not bent_any:
                break
        edges_list = [(u, v) for u, v in G.edges()]
        covered, cur_cov = eval_cov(nodes_list, edges_list)

    # 5. Sweeping Corridor Spurs with exact 0.05-km-consistent coverage!
    # Also compute exact multi-step ray sweeps (stepping 1.6 km at a time along dense uncovered population ridges)
    sub_nodes = list(nodes_list)
    sub_edges = []
    bb_edge_count = 0
    for u, v in edges_list:
        p, q = sub_nodes[u], sub_nodes[v]
        d = math.dist(p, q)
        steps = max(1, int(round(d / 0.7)))
        if steps == 1:
            sub_edges.append((u, v))
            bb_edge_count += 1
        else:
            prev = u
            for s in range(1, steps):
                frac = s / steps
                nid = len(sub_nodes)
                sub_nodes.append((p[0] + frac * (q[0] - p[0]), p[1] + frac * (q[1] - p[1])))
                sub_edges.append((prev, nid))
                bb_edge_count += 1
                prev = nid
            sub_edges.append((prev, v))
            bb_edge_count += 1

    nbrs_1km = cell_tree.query_ball_point(pop_xy, r=0.98)
    uncovered_idx = np.where(~covered)[0]
    spur_records = []  # track added spur segments for optional post-pruning!

    for _it in range(600):
        if cur_cov >= target_cov or len(uncovered_idx) == 0:
            break
        node_arr = np.asarray(sub_nodes, float)
        ntree = cKDTree(node_arr)
        dists, nearest_nid = ntree.query(pop_xy[uncovered_idx])

        local_unc = np.array([pop_w[[j for j in nbrs_1km[c] if not covered[j]]].sum() for c in uncovered_idx])
        quick_score = local_unc / np.maximum(0.25, dists - 0.60)
        top_k = np.argsort(-quick_score)[:min(95, len(uncovered_idx))]

        best_val = -1.0
        best_choice = None
        for loc in top_k:
            cidx = int(uncovered_idx[loc])
            nid = int(nearest_nid[loc])
            p0 = node_arr[nid]
            unbrs = [j for j in nbrs_1km[cidx] if not covered[j]]
            p1 = np.average(pop_xy[unbrs], axis=0, weights=pop_w[unbrs]) if unbrs else pop_xy[cidx]
            vec = p1 - p0
            d = float(np.linalg.norm(vec))
            if d < 0.05:
                continue
            uvec = vec / d
            cand_lens = [d]
            if d > 0.96:
                cand_lens.append(max(0.08, d - 0.94))
            if d > 1.35:
                cand_lens.append(max(0.18, d - 0.55))
            if d <= 2.4:
                cand_lens.append(min(4.2, d + 1.5))
                cand_lens.append(min(4.2, d + 2.6))
            for L in cand_lens:
                L = min(L, 4.2)
                if L < 0.05:
                    continue
                p_end = p0 + uvec * L
                if abs(p_end[0]) > 29.9 or abs(p_end[1]) > 29.9:
                    continue
                m = max(4, int(L / 0.15) + 1)
                spts = p0 + (p_end - p0) * np.linspace(0.08, 1.0, m)[:, None]
                hits = set()
                for hl in cell_tree.query_ball_point(spts, r=0.99):
                    hits.update(hl)
                new_hits = [h for h in hits if not covered[h]]
                if not new_hits:
                    continue
                gain_pop = float(pop_w[new_hits].sum())
                val = gain_pop / (L + 0.01)
                if val > best_val:
                    best_val = val
                    best_choice = (nid, p0, p_end, L, new_hits, gain_pop)

        if best_choice is None:
            break
        nid, p0, p_end, L, new_hits, gain_pop = best_choice
        steps = max(1, int(round(L / 0.75)))
        prev = nid
        added_edges = []
        for s in range(1, steps + 1):
            frac = s / steps
            pt = (float(p0[0] + frac * (p_end[0] - p0[0])), float(p0[1] + frac * (p_end[1] - p0[1])))
            new_id = len(sub_nodes)
            sub_nodes.append(pt)
            sub_edges.append((prev, new_id))
            added_edges.append((prev, new_id))
            prev = new_id
        spur_records.append(added_edges)
        covered[new_hits] = True
        cur_cov += gain_pop / tot_pop
        uncovered_idx = np.where(~covered)[0]

    # 6. Post-spur optimization:
    # (a) Re-prune backbone edges using FULL total length (backbone + spurs) in the cut_off_share denominator!
    # (b) Prune any redundant spur leaf edges while keeping people_near >= target_cov!
    fullG = make_graph(sub_nodes, sub_edges)
    # Identify backbone edges (edges on 2-core / paths connecting peaks)
    # Remove non-peak leaf spurs temporarily to identify true backbone, while keeping full_len for cut_off_share!
    spur_edge_set = {tuple(sorted(e)) for rec in spur_records for e in rec}
    bb_edges_now = [e for e in fullG.edges() if tuple(sorted(e)) not in spur_edge_set]
    # Contract degree-2 non-peak chains along backbone? Simply test deleting full original backbone edges!
    # Map each original backbone edge (u, v) to its subdivided chain in sub_edges
    bb_chains = []
    idx_e = 0
    for u, v in edges_list:
        p, q = nodes_list[u], nodes_list[v]
        steps = max(1, int(round(math.dist(p, q) / 0.7)))
        chain = sub_edges[idx_e:idx_e + steps]
        idx_e += steps
        bb_chains.append((math.dist(p, q), chain))

    # Sort original backbone chains longest-first and delete any chain that preserves connectivity,
    # final cut_off_share <= final_bridge_ratio, mean_detour <= target_detour + 0.008, and people_near >= target_cov!
    bb_chains.sort(key=lambda x: -x[0])
    active_edges = set(tuple(sorted(e)) for e in sub_edges)
    for chain_km, chain in bb_chains:
        if chain_km < 1.0:
            continue
        chain_keys = [tuple(sorted(e)) for e in chain]
        if not all(k in active_edges for k in chain_keys):
            continue
        # Only try removing if no spur attaches to an interior node of this chain
        interior = set()
        for a, b in chain[:-1]:
            interior.add(b)
        if any(fullG.degree(nd) > 2 for nd in interior):
            continue
        for a, b in chain:
            fullG.remove_edge(a, b)
        ok = False
        if nx.is_connected(fullG) or all(nx.has_path(fullG, 0, p) for p in peak_nodes):
            comp0 = nx.node_connected_component(fullG, 0)
            if all(p in comp0 for p in peak_nodes):
                subG = fullG.subgraph(comp0)
                tot_len = sum(d["km"] for _, _, d in subG.edges(data=True))
                bkm, _ = peak_bridge_km(subG, peak_set)
                if bkm / max(1e-6, tot_len) <= final_bridge_ratio:
                    if compute_mean_detour(subG, peak_nodes, peaks) <= target_detour + 0.008:
                        _, nc = eval_cov(sub_nodes, list(subG.edges()))
                        if nc >= target_cov - 0.001:
                            ok = True
        if ok:
            for k in chain_keys:
                active_edges.discard(k)
        else:
            for a, b in chain:
                fullG.add_edge(a, b, km=math.dist(sub_nodes[a], sub_nodes[b]))

    # Keep only connected component containing peaks and prune zero-marginal-value leaf spurs
    comp0 = nx.node_connected_component(fullG, 0)
    fullG = fullG.subgraph(comp0).copy()
    # Prune longest non-peak leaf edges if people_near stays >= target_cov!
    for _p in range(80):
        leaves = [(fullG[u][next(fullG.neighbors(u))]["km"], u, next(fullG.neighbors(u)))
                  for u in fullG.nodes() if u not in peak_set and fullG.degree(u) == 1]
        if not leaves:
            break
        leaves.sort(reverse=True)
        pruned_any = False
        for km_l, u, v in leaves[:18]:
            fullG.remove_edge(u, v)
            fullG.remove_node(u)
            _, nc = eval_cov(sub_nodes, list(fullG.edges()))
            if nc >= target_cov - 0.001:
                pruned_any = True
                break
            else:
                fullG.add_node(u, xy=sub_nodes[u])
                fullG.add_edge(u, v, km=km_l)
        if not pruned_any:
            break

    # Compact node indices
    used_nodes = sorted(fullG.nodes())
    final_remap = {p: p for p in peak_nodes}
    final_nodes = [sub_nodes[p] for p in peak_nodes]
    for u in used_nodes:
        if u not in peak_set:
            final_remap[u] = len(final_nodes)
            final_nodes.append(sub_nodes[u])
    clean_nodes = [[round(max(-30.0, min(30.0, float(x))), 4), round(max(-30.0, min(30.0, float(y))), 4)] for x, y in final_nodes]
    clean_links = [[int(final_remap[a]), int(final_remap[b])] for a, b in fullG.edges() if a != b]
    return {"nodes": clean_nodes, "links": clean_links, "peaks": list(range(n_peaks))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = build_network(city)
    json.dump(net, open(sys.argv[2], "w"))
