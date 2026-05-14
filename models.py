from __future__ import annotations

import math

import torch
from torch import nn


MODEL_VARIANTS = (
    "quddpm_baseline",
    "msquddpm_lite",
    "t_msquddpm_lite",
)


def kron_batched(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bij,bkl->bikjl", left, right).reshape(
        left.shape[0],
        left.shape[1] * right.shape[1],
        left.shape[2] * right.shape[2],
    )


def build_cnot_matrix(num_qubits: int, control: int, target: int) -> torch.Tensor:
    dim = 2**num_qubits
    matrix = torch.zeros((dim, dim), dtype=torch.complex64)
    control_mask = 1 << (num_qubits - 1 - control)
    target_mask = 1 << (num_qubits - 1 - target)
    for basis_index in range(dim):
        destination = basis_index
        if basis_index & control_mask:
            destination = basis_index ^ target_mask
        matrix[destination, basis_index] = 1.0 + 0.0j
    return matrix


class QuantumModelBase(nn.Module):
    def __init__(
        self,
        num_qubits: int = 4,
        num_timesteps: int = 5,
        hidden_dim: int = 256,
        generator_layers: int = 2,
        time_embedding_dim: int = 16,
    ) -> None:
        super().__init__()
        if num_qubits != 4:
            raise ValueError("This benchmark currently targets 4-qubit experiments.")

        self.num_qubits = num_qubits
        self.dim = 2**num_qubits
        self.num_timesteps = num_timesteps
        self.hidden_dim = hidden_dim
        self.generator_layers = generator_layers
        self.time_embedding_dim = time_embedding_dim
        self.angles_per_layer = num_qubits * 2
        self.feature_dim = 2 * self.dim * self.dim + 2

        initial_state = torch.zeros(self.dim, dtype=torch.complex64)
        initial_state[0] = 1.0 + 0.0j
        self.register_buffer("initial_state", initial_state)

        entanglers = [(0, 1), (1, 2), (2, 3), (3, 0)]
        self.entangler_names = []
        for index, (control, target) in enumerate(entanglers):
            name = f"cnot_{index}"
            self.register_buffer(name, build_cnot_matrix(num_qubits, control, target))
            self.entangler_names.append(name)

    def encode_density_matrix(self, rho: torch.Tensor) -> torch.Tensor:
        flattened_real = rho.real.reshape(rho.shape[0], -1)
        flattened_imag = rho.imag.reshape(rho.shape[0], -1)
        trace_real = rho.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True)
        purity = torch.einsum("bij,bji->b", rho, rho).real.unsqueeze(-1)
        return torch.cat([flattened_real, flattened_imag, trace_real, purity], dim=-1)

    def _single_qubit_full_gate(self, gate_2x2: torch.Tensor, qubit: int) -> torch.Tensor:
        batch_size = gate_2x2.shape[0]
        eye = torch.eye(2, dtype=torch.complex64, device=gate_2x2.device).unsqueeze(0)
        eye = eye.expand(batch_size, -1, -1)
        operators = [gate_2x2 if idx == qubit else eye for idx in range(self.num_qubits)]
        full_gate = operators[0]
        for operator in operators[1:]:
            full_gate = kron_batched(full_gate, operator)
        return full_gate

    def _apply_single_qubit_rotation(
        self,
        state: torch.Tensor,
        angles: torch.Tensor,
        qubit: int,
        gate_kind: str,
    ) -> torch.Tensor:
        half = angles / 2.0
        if gate_kind == "ry":
            cos_term = torch.cos(half).to(torch.complex64)
            sin_term = torch.sin(half).to(torch.complex64)
            gate = torch.stack(
                [
                    torch.stack([cos_term, -sin_term], dim=-1),
                    torch.stack([sin_term, cos_term], dim=-1),
                ],
                dim=-2,
            )
        elif gate_kind == "rz":
            negative_phase = torch.exp(-1j * half).to(torch.complex64)
            positive_phase = torch.exp(1j * half).to(torch.complex64)
            zero = torch.zeros_like(negative_phase)
            gate = torch.stack(
                [
                    torch.stack([negative_phase, zero], dim=-1),
                    torch.stack([zero, positive_phase], dim=-1),
                ],
                dim=-2,
            )
        else:
            raise ValueError(f"Unsupported gate kind: {gate_kind}")

        full_gate = self._single_qubit_full_gate(gate, qubit)
        return torch.einsum("bij,bj->bi", full_gate, state)

    def generate_statevectors_from_angles(self, parameters: torch.Tensor) -> torch.Tensor:
        batch_size = parameters.shape[0]
        angles = parameters.view(batch_size, self.generator_layers, self.num_qubits, 2)
        state = self.initial_state.unsqueeze(0).expand(batch_size, -1).clone()

        for layer_idx in range(self.generator_layers):
            for qubit in range(self.num_qubits):
                theta_y = angles[:, layer_idx, qubit, 0]
                theta_z = angles[:, layer_idx, qubit, 1]
                state = self._apply_single_qubit_rotation(state, theta_y, qubit, "ry")
                state = self._apply_single_qubit_rotation(state, theta_z, qubit, "rz")
            for name in self.entangler_names:
                entangler = getattr(self, name)
                state = torch.einsum("ij,bj->bi", entangler, state)

        return state / state.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def finalize_from_statevectors(
        self,
        statevectors: torch.Tensor,
        parameters: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized_statevectors = statevectors / statevectors.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        density_matrices = torch.einsum("bi,bj->bij", normalized_statevectors, normalized_statevectors.conj())
        return {
            "statevectors": normalized_statevectors,
            "density_matrices": density_matrices,
            "parameters": parameters,
        }


class QuDDPMLiteBaseline(QuantumModelBase):
    def __init__(
        self,
        num_qubits: int = 4,
        num_timesteps: int = 5,
        hidden_dim: int = 256,
        generator_layers: int = 2,
        time_embedding_dim: int = 16,
    ) -> None:
        super().__init__(
            num_qubits=num_qubits,
            num_timesteps=num_timesteps,
            hidden_dim=hidden_dim,
            generator_layers=generator_layers,
            time_embedding_dim=time_embedding_dim,
        )
        self.time_embedding = nn.Embedding(num_timesteps + 1, time_embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.feature_dim + time_embedding_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * self.dim),
        )

    def forward(self, noisy_density_matrix: torch.Tensor, timesteps: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encode_density_matrix(noisy_density_matrix)
        time_features = self.time_embedding(timesteps)
        raw_amplitudes = self.mlp(torch.cat([features, time_features], dim=-1))
        real_part, imag_part = raw_amplitudes.chunk(2, dim=-1)
        statevectors = torch.complex(real_part, imag_part)
        return self.finalize_from_statevectors(statevectors, raw_amplitudes)


class MSQuDDPMLite(QuantumModelBase):
    def __init__(
        self,
        num_qubits: int = 4,
        num_timesteps: int = 5,
        hidden_dim: int = 256,
        generator_layers: int = 2,
        time_embedding_dim: int = 16,
    ) -> None:
        super().__init__(
            num_qubits=num_qubits,
            num_timesteps=num_timesteps,
            hidden_dim=hidden_dim,
            generator_layers=generator_layers,
            time_embedding_dim=time_embedding_dim,
        )
        parameter_dim = generator_layers * self.angles_per_layer
        self.encoder = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.timestep_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, parameter_dim) for _ in range(num_timesteps + 1)]
        )

    def forward(self, noisy_density_matrix: torch.Tensor, timesteps: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(self.encode_density_matrix(noisy_density_matrix))
        raw_parameters = torch.zeros(
            (features.shape[0], self.generator_layers * self.angles_per_layer),
            dtype=features.dtype,
            device=features.device,
        )
        unique_timesteps = timesteps.unique(sorted=True).tolist()
        for timestep in unique_timesteps:
            mask = timesteps == int(timestep)
            raw_parameters[mask] = self.timestep_heads[int(timestep)](features[mask])

        parameters = math.pi * torch.tanh(raw_parameters)
        statevectors = self.generate_statevectors_from_angles(parameters)
        return self.finalize_from_statevectors(statevectors, parameters)


class TMSQuDDPMLite(QuantumModelBase):
    def __init__(
        self,
        num_qubits: int = 4,
        num_timesteps: int = 5,
        hidden_dim: int = 256,
        generator_layers: int = 2,
        time_embedding_dim: int = 16,
    ) -> None:
        super().__init__(
            num_qubits=num_qubits,
            num_timesteps=num_timesteps,
            hidden_dim=hidden_dim,
            generator_layers=generator_layers,
            time_embedding_dim=time_embedding_dim,
        )
        parameter_dim = generator_layers * self.angles_per_layer
        self.encoder = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.time_embedding = nn.Embedding(num_timesteps + 1, time_embedding_dim)
        self.time_modulation = nn.Sequential(
            nn.Linear(time_embedding_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
        )
        self.shared_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, parameter_dim),
        )

    def forward(self, noisy_density_matrix: torch.Tensor, timesteps: torch.Tensor) -> dict[str, torch.Tensor]:
        density_features = self.encoder(self.encode_density_matrix(noisy_density_matrix))
        time_features = self.time_embedding(timesteps)
        scale, shift = self.time_modulation(time_features).chunk(2, dim=-1)
        conditioned = density_features * (1.0 + 0.15 * torch.tanh(scale)) + 0.15 * shift
        raw_parameters = self.shared_head(conditioned)
        parameters = math.pi * torch.tanh(raw_parameters)
        statevectors = self.generate_statevectors_from_angles(parameters)
        return self.finalize_from_statevectors(statevectors, parameters)


def build_model(
    variant: str,
    num_qubits: int = 4,
    num_timesteps: int = 5,
    hidden_dim: int = 256,
    generator_layers: int = 2,
    time_embedding_dim: int = 16,
) -> nn.Module:
    if variant == "quddpm_baseline":
        return QuDDPMLiteBaseline(
            num_qubits=num_qubits,
            num_timesteps=num_timesteps,
            hidden_dim=hidden_dim,
            generator_layers=generator_layers,
            time_embedding_dim=time_embedding_dim,
        )
    if variant == "msquddpm_lite":
        return MSQuDDPMLite(
            num_qubits=num_qubits,
            num_timesteps=num_timesteps,
            hidden_dim=hidden_dim,
            generator_layers=generator_layers,
            time_embedding_dim=time_embedding_dim,
        )
    if variant == "t_msquddpm_lite":
        return TMSQuDDPMLite(
            num_qubits=num_qubits,
            num_timesteps=num_timesteps,
            hidden_dim=hidden_dim,
            generator_layers=generator_layers,
            time_embedding_dim=time_embedding_dim,
        )
    raise ValueError(f"Unknown model variant: {variant}")
