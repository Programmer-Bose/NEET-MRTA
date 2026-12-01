"""
f450_energy2.py
---------------
F450 Physical Energy Model for the Niching-Enhanced Evolutionary-Transformer
(NEET) framework for Multi-Robot Task Allocation (MRTA).

Platform
--------
DJI F450 quadrotor, AUW 1.5 kg, 8000 mAh 3S LiPo battery
    E_bat = 8000 mAh x 11.1 V = 88.8 Wh

Physical scaling (Section 4, normalised -> physical units)
----------------------------------------------------------
    position  [m]   = normalised coordinate x S_space ,  S_space = 100 m / unit
    velocity  [m/s] = normalised speed      x S_speed ,  S_speed =  10 (m/s) / unit
    The normalised speed range [1.5, 4.5] therefore maps to the scaled
    simulation range [15, 45] m/s (not the standard F450 operating range).
    travel time  t_ij = d_ij / v_ij   [s]

Energy per segment (all values in Wh)
-------------------------------------
    Travel : E = (C1 * v^2 + C2) * d          (simplified model that keeps the
                                               velocity-dependent aerodynamic term)
             C1 = 8.12e-7 Wh.s^2/m^3 ,  C2 = 4.81e-3 Wh/m
    Climb  : E = m * g * dh / (eta * 3600)    (only positive altitude change)
    Service: E = P_hover * t_service / 3600   (zero in the reported experiments)

Depth-of-discharge (battery used) drop [%]:
    E_m = E_total / E_bat x 100
The battery constraint E_m <= B_m (B_m = initial battery level of robot m, in %)
is checked by battery_exceeded().

All operations are batched and vectorised (no Python loops).
"""

import torch


class F450EnergyModel:
    """
    Stateless helper holding the F450 physical constants and tensor maths.
    Not an nn.Module.
    """

    # ---- F450 physical constants ----------------------------------------
    MASS_KG       = 1.5            # all-up weight [kg]
    G_MS2         = 9.81           # gravitational acceleration [m/s^2]
    BATTERY_Wh    = 88.8           # E_bat = 8000 mAh x 11.1 V [Wh]
    HOVER_POWER_W = 266.0          # measured hover draw [W] (service energy only)
    MOTOR_EFF     = 0.85           # motor + propeller efficiency (climb work only)

    # ---- Travel-energy coefficients (Eq. 27 of the manuscript) -----------
    C1 = 8.12e-7                   # [Wh.s^2/m^3]  velocity-dependent (aerodynamic) term
    C2 = 4.81e-3                   # [Wh/m]        velocity-independent term

    # ---- Normalised -> physical scaling ----------------------------------
    SPACE_SCALE   = 100.0          # S_space : m per normalised distance unit
    SPEED_SCALE   = 10.0           # S_speed : (m/s) per normalised speed unit

    _P_Wh_s = HOVER_POWER_W / 3600.0   # hover power in Wh/s (service energy)

    # ------------------------------------------------------------------
    @classmethod
    def travel_time_s(cls, completed_coords, speeds):
        """
        Physical tour duration, t_ij = d_ij / v_ij, summed over all legs.

        Parameters
        ----------
        completed_coords : [B, seq_len+1, 3]  normalised, depot appended at end
        speeds           : [B, seq_len]       normalised speed per leg

        Returns
        -------
        tour_time_s : [B]  tour duration in seconds
        """
        seg_vec = completed_coords[:, 1:, :] - completed_coords[:, :-1, :]
        dist_m  = torch.norm(seg_vec, dim=2) * cls.SPACE_SCALE      # [m]
        v_ms    = speeds * cls.SPEED_SCALE                          # [m/s]
        return (dist_m / v_ms).sum(dim=1)                           # [s]

    # ------------------------------------------------------------------
    @classmethod
    def compute_batch(
        cls,
        completed_coords,   # [B, seq_len+1, 3]  normalised
        speeds,              # [B, seq_len]       normalised
        service_times,       # [B, seq_len]       seconds
    ):
        """
        Vectorised, loop-free energy calculation over a full batch.

        Parameters
        ----------
        completed_coords : [B, seq_len+1, 3]
            Tour coordinates with the return-to-depot waypoint appended.
            First row = depot; rows 1..seq_len = tasks in visit order.
        speeds : [B, seq_len]
            Speed per leg in normalised units [1.5, 4.5].
        service_times : [B, seq_len]
            Service duration per waypoint in seconds (zeros if not modelled).

        Returns
        -------
        total_Wh : [B]  total energy consumed [Wh]
        soc_drop : [B]  depth-of-discharge drop E_m [%] (100 % = full battery)
        """
        # ---- Physical-unit conversion ------------------------------------
        seg_vec = completed_coords[:, 1:, :] - completed_coords[:, :-1, :]
        dist_m  = torch.norm(seg_vec, dim=2) * cls.SPACE_SCALE            # [m]
        climb_m = torch.clamp(seg_vec[:, :, 2], min=0.0) * cls.SPACE_SCALE # [m]
        v_ms    = speeds * cls.SPEED_SCALE                                # [m/s]

        # ---- Travel energy  E = (C1 v^2 + C2) d   [Wh] --------------------
        E_travel_Wh = (cls.C1 * v_ms ** 2 + cls.C2) * dist_m

        # ---- Climb energy  E = m g dh / (eta * 3600)  [Wh] ----------------
        E_climb_Wh = (cls.MASS_KG * cls.G_MS2 * climb_m) / (cls.MOTOR_EFF * 3600.0)

        # ---- Service / hover energy  [Wh] ---------------------------------
        E_service_Wh = cls._P_Wh_s * service_times

        # ---- Sum over all legs --------------------------------------------
        total_Wh = (E_travel_Wh + E_climb_Wh + E_service_Wh).sum(dim=1)

        # ---- Depth-of-discharge drop [%] -----------------------------------
        soc_drop = (total_Wh / cls.BATTERY_Wh) * 100.0
        return total_Wh, soc_drop

    # ------------------------------------------------------------------
    @classmethod
    def battery_exceeded(cls, soc_drop, initial_battery_pct=100.0):
        """
        Battery constraint E_m <= B_m (Eq. 38b).
        Returns True where the DoD drop exceeds the robot's initial battery level B_m [%].
        """
        return soc_drop > initial_battery_pct
