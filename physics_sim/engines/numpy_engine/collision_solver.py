import numpy as np

from .constants import EPS
from .contact import omega_cross_r, r_cross_j
from .entity_store import EntityStore
from .types import EntityType


class CollisionSolver:
    """Pushes touching entities apart and changes their velocities."""

    def __init__(self, store: EntityStore):
        self._store = store

    def resolve(
        self, pairs_by_type: dict[str, np.ndarray], friction_enabled: bool
    ) -> None:
        bb = pairs_by_type.get("ball_ball")
        if isinstance(bb, np.ndarray) and bb.size:
            self._resolve_ball_ball_pairs(bb, friction_enabled)

        br = pairs_by_type.get("ball_rect")
        if isinstance(br, np.ndarray) and br.size:
            self._resolve_ball_rectangle_pairs(br, friction_enabled)

        bc = pairs_by_type.get("ball_circle")
        if isinstance(bc, np.ndarray) and bc.size:
            self._resolve_ball_circle_pairs(bc, friction_enabled)

    def _resolve_ball_ball_pairs(
        self, pairs: np.ndarray, friction_enabled: bool
    ) -> None:
        store = self._store
        d = store.dimensions
        i_idx = pairs[:, 0]
        j_idx = pairs[:, 1]
        pos_i = store.positions[i_idx]
        pos_j = store.positions[j_idx]
        vel_i = store.velocities[i_idx]
        vel_j = store.velocities[j_idx]
        m_i = store.masses[i_idx]
        m_j = store.masses[j_idx]
        r_i = store.type_properties[EntityType.BALL]["radius"][i_idx]
        r_j = store.type_properties[EntityType.BALL]["radius"][j_idx]
        e_i = store.restitutions[i_idx]
        e_j = store.restitutions[j_idx]

        delta = pos_j - pos_i
        dist = np.linalg.norm(delta, axis=1)
        min_dist = r_i + r_j
        collide = (dist < min_dist) & (dist > EPS)
        if not np.any(collide):
            return

        idx = np.where(collide)[0]
        nrm = delta[idx] / dist[idx][:, None]
        rel_v = vel_i[idx] - vel_j[idx]
        v_n = np.sum(rel_v * nrm, axis=1)
        mask = v_n > 0.0

        # Resolve penetration for all colliding pairs to prevent sinking
        overlap_all = np.maximum(min_dist[idx] - dist[idx], 0.0)
        if np.any(overlap_all > 0.0):
            tm_all = m_i[idx] + m_j[idx]
            corr_i = nrm * ((overlap_all * (m_j[idx] / tm_all))[:, None])
            corr_j = nrm * ((overlap_all * (m_i[idx] / tm_all))[:, None])
            np.add.at(store.positions, i_idx[idx], -corr_i)
            np.add.at(store.positions, j_idx[idx], corr_j)

        if not np.any(mask):
            return

        sel = idx[mask]
        n = nrm[mask]
        vdot = v_n[mask]
        e = (e_i[sel] + e_j[sel]) * 0.5
        inv_mass = (1.0 / m_i[sel]) + (1.0 / m_j[sel])
        j_scalar = (-(1.0 + e) * vdot) / inv_mass
        imp = j_scalar[:, None] * n

        bi = i_idx[sel]
        bj = j_idx[sel]
        mi_sel = m_i[sel]
        mj_sel = m_j[sel]
        ri_sel = r_i[sel]
        rj_sel = r_j[sel]

        # Apply normal impulses
        np.add.at(store.velocities, bi, imp / mi_sel[:, None])
        np.add.at(store.velocities, bj, -imp / mj_sel[:, None])

        if not friction_enabled:
            return

        rot_i = store.enable_rotation[bi]
        rot_j = store.enable_rotation[bj]
        any_rot = rot_i | rot_j

        # 1) Pairs where rotation is disabled on both balls: friction at most stops the
        # sliding. Balls with several contacts share that limit between them.
        nr_mask = ~any_rot
        if np.any(nr_mask):
            bi_nr = bi[nr_mask]
            bj_nr = bj[nr_mask]
            n_nr = n[nr_mask]
            mi_nr = mi_sel[nr_mask]
            mj_nr = mj_sel[nr_mask]
            js_nr = j_scalar[nr_mask]

            rel = store.velocities[bi_nr] - store.velocities[bj_nr]
            v_n_comp = np.sum(rel * n_nr, axis=1)[:, None] * n_nr
            v_tan = rel - v_n_comp
            tan_norm = np.linalg.norm(v_tan, axis=1)
            t_mask = tan_norm > EPS
            if np.any(t_mask):
                t = v_tan[t_mask] / tan_norm[t_mask][:, None]
                mu = (
                    store.friction_coeffs[bi_nr[t_mask]]
                    + store.friction_coeffs[bj_nr[t_mask]]
                ) * 0.5
                inv_mass_nr = 1.0 / mi_nr[t_mask] + 1.0 / mj_nr[t_mask]
                stopping = tan_norm[t_mask] / inv_mass_nr
                contacts = np.bincount(np.concatenate([bi_nr[t_mask], bj_nr[t_mask]]))
                stopping /= np.maximum(contacts[bi_nr[t_mask]], contacts[bj_nr[t_mask]])
                f_mag = np.minimum(mu * np.abs(js_nr[t_mask]), stopping)
                f_imp = f_mag[:, None] * t
                np.add.at(
                    store.velocities,
                    bi_nr[t_mask],
                    -f_imp / mi_nr[t_mask][:, None],
                )
                np.add.at(
                    store.velocities,
                    bj_nr[t_mask],
                    f_imp / mj_nr[t_mask][:, None],
                )

        # 2) Pairs where rotation is enabled on at least one ball: standard rigid contact friction
        if np.any(any_rot):
            bi_r = bi[any_rot]
            bj_r = bj[any_rot]
            n_r = n[any_rot]
            mi_r = mi_sel[any_rot]
            mj_r = mj_sel[any_rot]
            ri_r = ri_sel[any_rot]
            rj_r = rj_sel[any_rot]
            roti_r = rot_i[any_rot]
            rotj_r = rot_j[any_rot]
            jn_r = np.abs(j_scalar[any_rot])

            r_vec_i = ri_r[:, None] * n_r
            r_vec_j = -rj_r[:, None] * n_r

            if d == 2:
                omega_i = np.where(roti_r, store.angular_velocities[bi_r], 0.0)
                omega_j = np.where(rotj_r, store.angular_velocities[bj_r], 0.0)
            else:
                omega_i = np.where(roti_r[:, None], store.angular_velocities[bi_r], 0.0)
                omega_j = np.where(rotj_r[:, None], store.angular_velocities[bj_r], 0.0)

            v_ci = store.velocities[bi_r] + omega_cross_r(omega_i, r_vec_i, d)
            v_cj = store.velocities[bj_r] + omega_cross_r(omega_j, r_vec_j, d)
            rel_c = v_ci - v_cj
            v_tan = rel_c - np.sum(rel_c * n_r, axis=1)[:, None] * n_r
            tan_norm = np.linalg.norm(v_tan, axis=1)
            t_mask = tan_norm > EPS

            if np.any(t_mask):
                bi_t = bi_r[t_mask]
                bj_t = bj_r[t_mask]
                mi_t = mi_r[t_mask]
                mj_t = mj_r[t_mask]
                ri_t = ri_r[t_mask]
                rj_t = rj_r[t_mask]
                roti_t = roti_r[t_mask]
                rotj_t = rotj_r[t_mask]
                r_vec_i_t = r_vec_i[t_mask]
                r_vec_j_t = r_vec_j[t_mask]
                t = v_tan[t_mask] / tan_norm[t_mask][:, None]

                # Solid sphere: I = 2/5 * m * r^2
                inv_I_i = np.where(roti_t, 1.0 / (0.4 * mi_t * ri_t * ri_t), 0.0)
                inv_I_j = np.where(rotj_t, 1.0 / (0.4 * mj_t * rj_t * rj_t), 0.0)

                k_t = (
                    (1.0 / mi_t)
                    + (1.0 / mj_t)
                    + inv_I_i * (ri_t * ri_t)
                    + inv_I_j * (rj_t * rj_t)
                )
                jt_noslip = tan_norm[t_mask] / k_t
                mu = (store.friction_coeffs[bi_t] + store.friction_coeffs[bj_t]) * 0.5
                jt_mag = np.minimum(jt_noslip, mu * jn_r[t_mask])
                jt_vec = -jt_mag[:, None] * t

                np.add.at(store.velocities, bi_t, jt_vec / mi_t[:, None])
                np.add.at(store.velocities, bj_t, -jt_vec / mj_t[:, None])

                if np.any(roti_t):
                    torque_i = r_cross_j(r_vec_i_t, jt_vec, d)
                    d_omega_i = (
                        torque_i * inv_I_i if d == 2 else torque_i * inv_I_i[:, None]
                    )
                    np.add.at(store.angular_velocities, bi_t, d_omega_i)

                if np.any(rotj_t):
                    torque_j = r_cross_j(r_vec_j_t, -jt_vec, d)
                    d_omega_j = (
                        torque_j * inv_I_j if d == 2 else torque_j * inv_I_j[:, None]
                    )
                    np.add.at(store.angular_velocities, bj_t, d_omega_j)

    def _apply_ball_static_obstacle_response(
        self,
        bi_sel: np.ndarray,
        oi_sel: np.ndarray,
        n_sel: np.ndarray,
        v_n_sel: np.ndarray,
        overlap_sel: np.ndarray,
        friction_enabled: bool,
    ) -> None:
        """Apply normal impulse, positional separation, and friction for ball vs static obstacle."""
        store = self._store
        d = store.dimensions
        be = store.restitutions[bi_sel]
        mb = store.masses[bi_sel]
        rb = store.type_properties[EntityType.BALL]["radius"][bi_sel]

        # Normal reflection (jn_over_m > 0 since v_n_sel < 0)
        jn_over_m = -(1.0 + be) * v_n_sel
        np.add.at(store.velocities, bi_sel, jn_over_m[:, None] * n_sel)

        # Positional separation
        pos_overlap = np.maximum(overlap_sel, 0.0)
        if np.any(pos_overlap > 0.0):
            np.add.at(store.positions, bi_sel, n_sel * pos_overlap[:, None])

        if not friction_enabled:
            return

        rot_b = store.enable_rotation[bi_sel]

        # 1) Non-rotating balls: friction at most stops the sliding. Balls with several
        # contacts share that limit between them.
        nr_mask = ~rot_b
        if np.any(nr_mask):
            bi_nr = bi_sel[nr_mask]
            oi_nr = oi_sel[nr_mask]
            n_nr = n_sel[nr_mask]
            jn_om_nr = jn_over_m[nr_mask]

            vel_b = store.velocities[bi_nr]
            tangential = vel_b - np.sum(vel_b * n_nr, axis=1)[:, None] * n_nr
            tan_speed = np.linalg.norm(tangential, axis=1)
            tmask = tan_speed > EPS
            if np.any(tmask):
                t = tangential[tmask] / tan_speed[tmask][:, None]
                mu = (
                    store.friction_coeffs[bi_nr[tmask]]
                    + store.friction_coeffs[oi_nr[tmask]]
                ) * 0.5
                contacts = np.bincount(bi_nr[tmask])[bi_nr[tmask]]
                stopping = tan_speed[tmask] / contacts
                f_imp = np.minimum(mu * jn_om_nr[tmask], stopping)[:, None] * t
                np.add.at(store.velocities, bi_nr[tmask], -f_imp)

        # 2) Rotating balls: standard rigid contact friction driving contact slip toward zero
        if np.any(rot_b):
            bi_r = bi_sel[rot_b]
            oi_r = oi_sel[rot_b]
            n_r = n_sel[rot_b]
            mb_r = mb[rot_b]
            rb_r = rb[rot_b]
            jn_r = mb_r * jn_over_m[rot_b]

            r_vec_b = -rb_r[:, None] * n_r
            omega_b = store.angular_velocities[bi_r]
            v_cb = store.velocities[bi_r] + omega_cross_r(omega_b, r_vec_b, d)
            v_tan = v_cb - np.sum(v_cb * n_r, axis=1)[:, None] * n_r
            tan_norm = np.linalg.norm(v_tan, axis=1)
            tmask = tan_norm > EPS

            if np.any(tmask):
                bi_t = bi_r[tmask]
                oi_t = oi_r[tmask]
                mb_t = mb_r[tmask]
                rb_t = rb_r[tmask]
                r_vec_b_t = r_vec_b[tmask]
                t = v_tan[tmask] / tan_norm[tmask][:, None]

                inv_I_b = 1.0 / (0.4 * mb_t * rb_t * rb_t)
                k_t = (1.0 / mb_t) + inv_I_b * (rb_t * rb_t)
                jt_noslip = tan_norm[tmask] / k_t
                mu = (store.friction_coeffs[bi_t] + store.friction_coeffs[oi_t]) * 0.5
                jt_mag = np.minimum(jt_noslip, mu * jn_r[tmask])
                jt_vec = -jt_mag[:, None] * t

                np.add.at(store.velocities, bi_t, jt_vec / mb_t[:, None])
                torque_b = r_cross_j(r_vec_b_t, jt_vec, d)
                d_omega_b = (
                    torque_b * inv_I_b if d == 2 else torque_b * inv_I_b[:, None]
                )
                np.add.at(store.angular_velocities, bi_t, d_omega_b)

    def _resolve_ball_circle_pairs(
        self, pairs: np.ndarray, friction_enabled: bool
    ) -> None:
        store = self._store
        bi = pairs[:, 0]
        ci = pairs[:, 1]
        bp = store.positions[bi]
        bv = store.velocities[bi]
        br = store.type_properties[EntityType.BALL]["radius"][bi]

        cp = store.positions[ci]
        cr = store.type_properties[EntityType.CIRCLE_OBSTACLE]["radius"][ci]

        delta = bp - cp
        dist = np.linalg.norm(delta, axis=1)
        min_dist = br + cr
        collide = (dist < min_dist) & (dist > EPS)
        if not np.any(collide):
            return

        idx = np.where(collide)[0]
        n = delta[idx] / dist[idx][:, None]
        v_n = np.sum(bv[idx] * n, axis=1)
        move_mask = v_n < 0.0
        if not np.any(move_mask):
            return

        sel = idx[move_mask]
        n_sel = n[move_mask]
        overlap_sel = min_dist[sel] - dist[sel]
        self._apply_ball_static_obstacle_response(
            bi_sel=bi[sel],
            oi_sel=ci[sel],
            n_sel=n_sel,
            v_n_sel=v_n[move_mask],
            overlap_sel=overlap_sel,
            friction_enabled=friction_enabled,
        )

    def _resolve_ball_rectangle_pairs(
        self, pairs: np.ndarray, friction_enabled: bool
    ) -> None:
        store = self._store
        d = store.dimensions
        bi = pairs[:, 0]
        ri = pairs[:, 1]
        bp = store.positions[bi]
        bv = store.velocities[bi]
        br = store.type_properties[EntityType.BALL]["radius"][bi]

        rp = store.positions[ri]
        rw = store.type_properties[EntityType.RECTANGLE_OBSTACLE]["width"][ri]
        rh = store.type_properties[EntityType.RECTANGLE_OBSTACLE]["height"][ri]

        half_extents = np.empty((len(ri), d), dtype=np.float64)
        half_extents[:, 0] = 0.5 * rw
        half_extents[:, 1] = 0.5 * rh
        if d == 3:
            depth_list = store.type_properties[EntityType.RECTANGLE_OBSTACLE]["depth"]
            rd = np.array([float(depth_list[k]) for k in ri], dtype=np.float64)
            half_extents[:, 2] = 0.5 * rd

        box_min = rp - half_extents
        box_max = rp + half_extents

        closest = np.clip(bp, box_min, box_max)
        delta = bp - closest
        dist = np.linalg.norm(delta, axis=1)
        collide = dist < br
        if not np.any(collide):
            return

        idx = np.where(collide)[0]
        nz = dist[idx] > EPS
        normals = np.zeros((len(idx), d), dtype=np.float64)
        overlaps = np.zeros((len(idx),), dtype=np.float64)

        if np.any(nz):
            normals[nz] = delta[idx][nz] / dist[idx][nz][:, None]
            overlaps[nz] = br[idx][nz] - dist[idx][nz]

        dz = ~nz
        if np.any(dz):
            ii = idx[dz]
            face_dists_cols = []
            for axis in range(d):
                face_dists_cols.append(np.abs(bp[ii, axis] - box_min[ii, axis]))
                face_dists_cols.append(np.abs(bp[ii, axis] - box_max[ii, axis]))
            face_dists = np.stack(face_dists_cols, axis=1)
            face_arg = np.argmin(face_dists, axis=1)
            rows = np.arange(len(ii))
            min_face_dist = face_dists[rows, face_arg]
            axis_chosen = face_arg // 2
            sign_chosen = np.where(face_arg % 2 == 0, -1.0, 1.0)
            normals_d = np.zeros((len(ii), d), dtype=np.float64)
            normals_d[rows, axis_chosen] = sign_chosen
            normals[dz] = normals_d
            overlaps[dz] = br[ii] + min_face_dist

        v_n = np.sum(bv[idx] * normals, axis=1)
        move_mask = v_n < 0.0
        if not np.any(move_mask):
            return

        sel = idx[move_mask]
        self._apply_ball_static_obstacle_response(
            bi_sel=bi[sel],
            oi_sel=ri[sel],
            n_sel=normals[move_mask],
            v_n_sel=v_n[move_mask],
            overlap_sel=overlaps[move_mask],
            friction_enabled=friction_enabled,
        )
