import math

import torch

from gym.envs.go2.go2 import Go2
from gym.utils.sampling import masked_update


class Go2Osc(Go2):
    """ORC(111) oscillator dynamics and phase rewards for Go2.

    ``cfg.osc`` supplies the reference command-schedule and noise parameters.
    Phases reset independently; rewards use continuous phases and foot forces.
    Forward commands are discrete centers plus ``cfg.commands.var`` noise.
    Leg-indexed oscillator buffers use the paper order: RF, LF, RH, LH.
    """

    LEG_NAMES = ("RF", "LF", "RH", "LH")
    _ASSET_LEG_PREFIXES = {"RF": "FR", "LF": "FL", "RH": "RR", "LH": "RL"}

    def _init_buffers(self):
        super()._init_buffers()
        if self.feet_indices.numel() != 4:
            raise ValueError("Go2Osc requires exactly four feet in the robot layout")

        gravity = getattr(getattr(self.cfg, "sim", None), "gravity", (0, 0, -9.81))
        self._gravity_magnitude = math.hypot(*gravity)
        if (
            self.cfg.asset.disable_gravity
            or not math.isfinite(self._gravity_magnitude)
            or self._gravity_magnitude <= 0
        ):
            raise ValueError("Go2Osc requires nonzero gravity to normalize GRFs")

        # Cache this here so we don't have to recompute it every time
        # This assumes that the robot's mass doesn't change very much between episodes
        self.weight = self._backend.link_mass.sum(dim=1, keepdim=True) * self._gravity_magnitude

        # Resolve the paper's leg labels to Go2 asset bodies and joints.
        leg_prefixes = [self._ASSET_LEG_PREFIXES[leg] for leg in self.LEG_NAMES]
        foot_names = [f"{prefix}_foot" for prefix in leg_prefixes]
        self._oscillator_feet_indices = torch.tensor(
            self.robot_layout.body_indices(foot_names),
            device=self.device,
            dtype=torch.long,
        )
        self.oscillators = torch.zeros(self.num_envs, 4, device=self.device)
        self.oscillators_vel = torch.zeros_like(self.oscillators)
        self.oscillator_obs = torch.zeros(self.num_envs, 8, device=self.device)
        self.grf = torch.zeros_like(self.oscillators)
        self.osc_omega = torch.full(
            (self.num_envs, 1),
            self.cfg.osc.omega_min,
            device=self.device,
            dtype=self.oscillators.dtype,
        )
        self.osc_coupling = torch.full_like(self.osc_omega, self.cfg.osc.coupling_stop)
        self.osc_offset = torch.full_like(self.osc_omega, self.cfg.osc.offset)

        self.osc_omega_target = self.cfg.osc.omega_min * torch.ones(
            self.num_envs, 1, device=self.device
        )
        self.osc_omega_dir = torch.zeros(self.num_envs, 1, device=self.device)

        self.osc_enabled = torch.ones_like(self.oscillators, device=self.device, dtype=torch.bool)
        self.kp_obs = torch.ones(self.num_envs, 1, device=self.device) * self.cfg.control.stiffness["hip"]
        self.kd_obs = torch.ones(self.num_envs, 1, device=self.device) * self.cfg.control.damping["hip"]

        command_centers = torch.tensor(
            self.command_ranges["lin_vel_x"], device=self.device, dtype=torch.float
        )
        if command_centers.ndim != 1 or command_centers.numel() == 0:
            raise ValueError("Forward command centers must be a nonempty sequence")

        hip_names = [f"{prefix}_hip_joint" for prefix in leg_prefixes]
        self._hip_indices = torch.tensor(
            self.robot_layout.dof_indices(hip_names),
            device=self.device,
            dtype=torch.long,
        )
        self._update_oscillator_observations()

    def _reset_idx(self, reset_mask):
        if not reset_mask.any():
            return
        super()._reset_idx(reset_mask)
        # The PD controller adds the nominal pose to these position offsets.
        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_history.masked_fill_(reset_mask.unsqueeze(1), 0.0)

    def _reset_system(self, reset_mask):
        super()._reset_system(reset_mask)

        # Need to incorporate reset mask
        if self.cfg.control.randomize_gains:
            self.reset_gains_and_obs(reset_mask)

        self._reset_oscillators(reset_mask)

    def reset_gains_and_obs(self, reset_mask):
        # Randomize each environment's low-level controller gains
        # Update the observations for low-level controller gains
        candidate_p = (torch.rand(self.num_envs, 1, device=self.device) * (self.cfg.control.stiffness_range[1] - self.cfg.control.stiffness_range[0]) + self.cfg.control.stiffness_range[0]).expand(self.num_envs, self.p_gains.size()[1])
        masked_update(self.p_gains, candidate_p, reset_mask)
        candidate_d = (torch.rand(self.num_envs, 1, device=self.device) * (self.cfg.control.damping_range[1] - self.cfg.control.damping_range[0]) + self.cfg.control.damping_range[0]).expand(self.num_envs, self.d_gains.size()[1])
        masked_update(self.d_gains, candidate_d, reset_mask)
        # Update observations
        self.kp_obs[:,0] = self.p_gains[:,0]
        self.kd_obs[:,0] = self.d_gains[:,0]

    def _step_omega(self, dt):
        # Step the oscillator frequency, omega
        # 1st order system, like an RC circuit
        # This is meant to slow the rate at which omega can change, encouraging the policy to stick to an omega
        #self.osc_omega += dt * (1 / self.cfg.osc.omega_constant) * (torch.clamp(input=self.osc_omega_target, min=self.cfg.osc.omega_min, max=self.cfg.osc.omega_max) - self.osc_omega)

        # Actually, just give the model control of the rate of change directly
        self.osc_omega += dt * torch.clamp(input=self.osc_omega_dir, min=-1.0, max=1.0)
        self.osc_omega = torch.clamp(input=self.osc_omega, min=self.cfg.osc.omega_min, max=self.cfg.osc.omega_max)

    def _reset_oscillators(self, reset_mask):
        phases = torch.rand_like(self.oscillators) * (2 * math.pi)
        masked_update(self.oscillators, phases, reset_mask)
        # Reset contacts may be stale until the backend takes a physics step.
        self.grf.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        # masked_update(self.oscillators_vel, self._compute_phase_velocity(), reset_mask)
        # self._update_oscillator_parameters(reset_mask=reset_mask)
        # self._update_oscillator_observations(reset_mask)
        masked_update(self.osc_omega_dir, torch.zeros_like(self.osc_omega_dir), reset_mask)

    def _compute_grf(self, grf_norm=True):
        """Return RF, LF, RH, LH force magnitudes, optionally divided by weight."""
        forces = self.contact_forces[:, self._oscillator_feet_indices, :]
        magnitudes = torch.linalg.vector_norm(forces, dim=-1)
        if not grf_norm:
            return magnitudes
        # Read applied masses here: startup randomization runs after buffer setup.
        return (magnitudes / self.weight).clamp(0.0, 1.0)

    def _update_oscillator_parameters(self, reset_mask=None):
        """Apply the command-dependent frequency and feedback schedule, Eq. (5)."""
        osc = self.cfg.osc
        speed = self.commands[:, :1].abs()
        stopped = speed <= osc.stop_threshold
        moving_speed = (speed - osc.stop_threshold).clamp_min(0.0)

        offset = stopped.to(self.oscillators.dtype) * osc.offset

        # omega = torch.where(
        #     stopped,
        #     osc.omega_stop,
        #     (osc.omega_step + osc.omega_slope * moving_speed).clamp(0.0, osc.omega_max),
        # )
        # omega = torch.where(
        #     stopped,
        #     osc.omega_stop,
        #     (osc.omega_step + osc.omega_slope * torch.abs(speed)).clamp_min(osc.omega_max),
        # )

        coupling = torch.where(
            stopped,
            osc.coupling_stop,
            (osc.coupling_step + osc.coupling_slope * moving_speed).clamp(
                0.0, osc.coupling_max
            ),
        )
        # coupling = torch.where(
        #     stopped,
        #     osc.coupling_stop,
        #     osc.coupling_step,
        # )
        #
        omega = self.osc_omega + torch.randn_like(self.osc_omega) * osc.omega_var
        coupling = coupling + torch.randn_like(coupling) * osc.coupling_var

        omega = omega.clamp_min(osc.omega_min)  # 0.1
        coupling = coupling.clamp_min(0.0)

        for target, value in (
            (self.osc_omega, omega),
            (self.osc_coupling, coupling),
            (self.osc_offset, offset),
        ):
            if reset_mask is None:
                target.copy_(value)
            else:
                masked_update(target, value, reset_mask)

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self._update_oscillator_parameters()

    def _post_physics_step(self):
        super()._post_physics_step()
        if not self.cfg.TRAINING:
            self._nullify_oscillators()
        self._step_omega(self.dt / self.cfg.control.decimation)
        self._step_oscillators(self.dt / self.cfg.control.decimation)

    def _nullify_oscillators(self):
        for e in range(self.osc_enabled.shape[0]):
            for o in range(4):
                if not self.osc_enabled[e, o].item():
                    self.oscillators[e, o] = 0
                    self.oscillator_obs[e, 2 * o] = torch.cos(self.oscillators[e, o])
                    self.oscillator_obs[e, 2 * o + 1] = torch.sin(self.oscillators[e, o])

    def _step_oscillators(self, dt=None):
        """Advance Eq. (4) with fresh foot forces at the physics timestep."""
        if dt is None:
            dt = self.dt / self.cfg.control.decimation

        self.grf.copy_(self._compute_grf())

        # Got rid of the compute phase velocity function because I hated it
        feedback = self.grf * self.osc_coupling * (torch.cos(self.oscillators) + self.osc_offset)
        self.oscillators_vel = self.osc_omega - feedback

        # Reference process noise is in cycles/s, before conversion to rad/s.
        self.oscillators_vel.add_(self.cfg.osc.process_noise_std * torch.randn_like(self.oscillators_vel))

        # self.oscillators_vel *= 2 * math.pi

        # self.oscillators_vel.copy_(velocity)
        # add_ is supposed to be more memory efficient when you have to multiply the added tensor by a scalar
        self.oscillators.add_(self.oscillators_vel, alpha=dt * 2 * math.pi).remainder_(2 * math.pi)
        self._update_oscillator_observations()

    def _update_oscillator_observations(self, reset_mask=None):
        observations = torch.cat(
            (torch.cos(self.oscillators), torch.sin(self.oscillators)), dim=1
        )
        if reset_mask is None:
            self.oscillator_obs.copy_(observations)
        else:
            masked_update(self.oscillator_obs, observations, reset_mask)

    def _resample_commands(self, command_mask):
        """Sample reference-style command centers, noise, and standing cases."""
        if not command_mask.any():
            return
        super()._resample_commands(command_mask)
        # Random sampling of command space is already done in the parent class

        # candidate = torch.empty_like(self.commands)
        # centers = torch.tensor(
        #     self.command_ranges["lin_vel_x"], device=self.device, dtype=torch.float
        # )
        # indices = torch.randint(centers.numel(), (self.num_envs,), device=self.device)
        # candidate[:, 0] = (
        #     centers[indices] + torch.randn_like(candidate[:, 0]) * self.cfg.commands.var
        # )
        # candidate[:, 1] = (
        #     2 * torch.rand(self.num_envs, device=self.device) - 1
        # ) * self.command_ranges["lin_vel_y"]
        # candidate[:, 2] = (
        #     2 * torch.rand(self.num_envs, device=self.device) - 1
        # ) * self.command_ranges["yaw_vel"]

        candidate = self.commands

        if 0.0 in self.command_ranges["lin_vel_x"]:
            # Independently include forward-only, rotation-only, and zero commands.
            candidate[:, 1:] *= torch.rand(self.num_envs, 1, device=self.device) < 0.8
            candidate[:, :2] *= torch.rand(self.num_envs, 1, device=self.device) < 0.8
            candidate *= torch.rand(self.num_envs, 1, device=self.device) < 0.9
        masked_update(self.commands, candidate, command_mask)
        # self._update_oscillator_parameters(command_mask)
        # masked_update(
        #     self.oscillators_vel, self._compute_phase_velocity(), command_mask
        # )

    def _reward_swing_grf(self):
        """Penalize loading during positive-sine swing."""
        swing = torch.sin(self.oscillators).clamp_min(0.0)
        return -(self.grf * swing).sum(dim=1)

    def _reward_stance_grf(self):
        """Reward loading during negative-sine stance."""
        stance = (-torch.sin(self.oscillators)).clamp_min(0.0)
        return (self.grf * stance).sum(dim=1)

    def _reward_cursorial(self):
        """Penalize hip abduction/adduction away from zero."""
        hip_positions = self.get_state("dof_pos").index_select(1, self._hip_indices)
        return -hip_positions.square().mean(dim=1)

    def _reward_action_rate(self):
        """Match the reference first-difference penalty."""
        n = self.num_actuators
        change = (
            self.dof_pos_history[:, :n]
            - self.dof_pos_history[:, n:2 * n]
        )
        denominator = (self.dt * self.cfg.control.decimation) ** 2
        return -change.square().sum(dim=1) / denominator

    def _reward_action_rate2(self):
        """Match the reference second-difference penalty."""
        n = self.num_actuators
        change = (
            self.dof_pos_history[:, :n]
            - 2 * self.dof_pos_history[:, n:2 * n]
            + self.dof_pos_history[:, 2 * n:]
        )
        denominator = (self.dt * self.cfg.control.decimation) ** 2
        return -change.square().sum(dim=1) / denominator

    def _reward_small_omega(self):
        # Reward encourages omega near 0, or at least away from the maximum value
        sigma = ((self.cfg.osc.omega_max - self.cfg.osc.omega_min) / 2)**2 / (-math.log(0.5))
        # This sigma puts reward=0.5 at halfway between the max and min values
        return self._sqrdexp(self.osc_omega, sigma=sigma).sum(dim=1)
