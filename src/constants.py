"""Physical constants and canonical parameter-resolution rules.

Transport, binding, and OECT modules all obtain neurotransmitter parameters
through this module. Keeping unit conversion and legacy-policy handling here
prevents component-specific interpretations of the same configuration.
"""


from collections.abc import Mapping
from typing import Dict, Any
import numpy as np

# Physical constants
BOLTZMANN = 1.380649e-23  # J/K
ELEMENTARY_CHARGE = 1.602176634e-19  # C
AVOGADRO = 6.02214076e23  # mol^-1

# Unit conversions
UM_TO_M = 1e-6
MS_TO_S = 1e-3
NM_TO_M = 1e-9

Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA = "legacy_divide_lambda"
Q_EFF_TORTUOSITY_POLICY_LUMPED = "lumped"
Q_EFF_TORTUOSITY_POLICY_DEFAULT = Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA
Q_EFF_TORTUOSITY_POLICIES = (
    Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    Q_EFF_TORTUOSITY_POLICY_LUMPED,
)
_Q_EFF_TORTUOSITY_POLICY_ALIASES = {
    "legacy": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "compat": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "compatible": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "compatibility": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "divide_lambda": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "divide_by_lambda": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "legacy_divide_lambda": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "legacy_divide_by_lambda": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "tortuosity_corrected": Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA,
    "lumped": Q_EFF_TORTUOSITY_POLICY_LUMPED,
    "direct": Q_EFF_TORTUOSITY_POLICY_LUMPED,
    "raw": Q_EFF_TORTUOSITY_POLICY_LUMPED,
    "effective": Q_EFF_TORTUOSITY_POLICY_LUMPED,
}


def convert_to_numeric(value):
    """Convert a numeric string, including scientific notation, to ``float``."""
    if isinstance(value, str):
        return float(value.replace("_", ""))
    return value


def _has_explicit_value(mapping: Mapping[str, Any], key: str) -> bool:
    if key not in mapping:
        return False
    value = mapping.get(key)
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def _finite_numeric(value: Any, name: str) -> float:
    try:
        number = float(convert_to_numeric(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return float(number)


def _resolve_root_or_legacy_sim_value(
    config: Mapping[str, Any],
    key: str,
    *,
    default: float | None = None,
) -> float:
    sim_cfg = config.get("sim")
    sim = sim_cfg if isinstance(sim_cfg, Mapping) else {}
    has_root = _has_explicit_value(config, key)
    has_sim = _has_explicit_value(sim, key)
    if has_root:
        root_value = _finite_numeric(config[key], key)
        if has_sim:
            sim_value = _finite_numeric(sim[key], f"sim.{key}")
            if not np.isclose(root_value, sim_value, rtol=0.0, atol=0.0):
                raise ValueError(
                    f"sim.{key} conflicts with top-level {key}; top-level {key} is the canonical "
                    "transport value used by the simulator."
                )
        return root_value
    if has_sim:
        return _finite_numeric(sim[key], f"sim.{key}")
    if default is not None:
        return float(default)
    raise ValueError(f"{key} is required as a top-level transport parameter.")


def resolve_transport_physics(
    config: Mapping[str, Any],
    *,
    default_alpha: float | None = None,
    default_clearance_rate: float | None = None,
) -> tuple[float, float]:
    """Resolve ECS volume fraction and first-order clearance without UI/backend drift.

    Top-level ``alpha`` and ``clearance_rate`` are canonical. Legacy ``sim.*``
    values are accepted only when the top-level value is absent or numerically
    identical, so dashboard previews and backend transport cannot silently
    disagree.
    """

    alpha = _resolve_root_or_legacy_sim_value(config, "alpha", default=default_alpha)
    if alpha <= 0.0:
        raise ValueError("alpha must be finite and positive.")
    if alpha > 1.0:
        raise ValueError("alpha must not exceed 1.0.")
    clearance_rate = _resolve_root_or_legacy_sim_value(
        config,
        "clearance_rate",
        default=default_clearance_rate,
    )
    if clearance_rate < 0.0:
        raise ValueError("clearance_rate must be finite and non-negative.")
    return alpha, clearance_rate


def normalize_q_eff_tortuosity_policy(value: Any | None) -> str:
    """Normalize the configured OECT q_eff_e interpretation policy."""
    if value is None:
        return Q_EFF_TORTUOSITY_POLICY_DEFAULT
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if not key:
        return Q_EFF_TORTUOSITY_POLICY_DEFAULT
    try:
        return _Q_EFF_TORTUOSITY_POLICY_ALIASES[key]
    except KeyError as exc:
        allowed = ", ".join(Q_EFF_TORTUOSITY_POLICIES)
        raise ValueError(f"transduction.q_eff_tortuosity_policy must be one of: {allowed}.") from exc


def q_eff_tortuosity_policy(config: Dict[str, Any]) -> str:
    """Return the q_eff_e/tortuosity interpretation policy for a config."""
    transduction = config.get("transduction")
    if isinstance(transduction, dict) and "q_eff_tortuosity_policy" in transduction:
        return normalize_q_eff_tortuosity_policy(transduction.get("q_eff_tortuosity_policy"))
    if "q_eff_tortuosity_policy" in config:
        return normalize_q_eff_tortuosity_policy(config.get("q_eff_tortuosity_policy"))
    return Q_EFF_TORTUOSITY_POLICY_DEFAULT


def get_nt_params(config: Dict[str, Any], nt_type: str) -> Dict[str, Any]:
    """
    Extract neurotransmitter-specific parameters from configuration.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary loaded from YAML
    nt_type : str
        Neurotransmitter type ('DA', '5HT', 'SERO', or 'CTRL')
        
    Returns
    -------
    dict
        Dictionary containing parameters for the specified neurotransmitter
        
    Raises
    ------
    ValueError
        If nt_type is not found in configuration
    """
    if nt_type not in config['neurotransmitters']:
        available = list(config['neurotransmitters'].keys())
        raise ValueError(f"Invalid neurotransmitter type: {nt_type}. Available: {available}")
    
    params = config['neurotransmitters'][nt_type].copy()
    
    if 'q_eff_e' in params:
        # ``legacy_divide_lambda`` reproduces the published baseline. The
        # ``lumped`` policy supports calibrated q_eff values that already
        # include tissue effects, avoiding a second tortuosity correction.
        raw_q = convert_to_numeric(params['q_eff_e'])
        policy = q_eff_tortuosity_policy(config)
        if policy == Q_EFF_TORTUOSITY_POLICY_LEGACY_DIVIDE_LAMBDA:
            lam = float(convert_to_numeric(params.get('lambda', 1.0)))
            if not np.isfinite(lam) or lam <= 0.0:
                raise ValueError("neurotransmitter lambda must be finite and positive for q_eff_e tortuosity scaling.")
            params['q_eff_e'] = raw_q / lam
        elif policy == Q_EFF_TORTUOSITY_POLICY_LUMPED:
            params['q_eff_e'] = raw_q
        else:
            raise ValueError(f"Unsupported q_eff_e tortuosity policy: {policy}")
    
    # Descriptive fields such as ``name`` remain untouched.
    numeric_fields = ['D_m2_s', 'lambda', 'k_on_M_s', 'k_off_s', 'q_eff_e', 'damkohler']
    for key in numeric_fields:
        if key in params:
            params[key] = convert_to_numeric(params[key])
    
    return params


def get_effective_diffusion_coefficient(config: Dict[str, Any], nt_type: str) -> float:
    """
    Calculate effective diffusion coefficient accounting for tortuosity.
    
    The effective diffusion coefficient in brain tissue is:
    D_eff = D / lambda^2
    
    Parameters
    ----------
    config : dict
        Configuration dictionary
    nt_type : str
        Neurotransmitter type
        
    Returns
    -------
    float
        Effective diffusion coefficient in m^2/s
    """
    nt_params = get_nt_params(config, nt_type)
    D = nt_params['D_m2_s']
    lambda_val = nt_params['lambda']
    
    return D / (lambda_val ** 2)


def calculate_damkohler_number(config: Dict[str, Any], nt_type: str, 
                              concentration_M: float) -> float:
    """
    Calculate Damkohler number for a given configuration and concentration.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary
    nt_type : str
        Neurotransmitter type
    concentration_M : float
        Concentration in M
        
    Returns
    -------
    float
        Damkohler number (dimensionless)
    """
    nt_params = get_nt_params(config, nt_type)
    k_on = nt_params['k_on_M_s']
    k_off = nt_params['k_off_s']
    
    # Characteristic binding time. In explicit irreversible-capture mode,
    # k_off can be zero; at zero concentration that means no finite reaction
    # relaxation rather than a Python division error.
    rate_sum = k_on * concentration_M + k_off
    tau_bind = float('inf') if rate_sum <= 0.0 else 1 / rate_sum
    
    # Reference diffusion time across an aptamer-scale capture radius.
    D = nt_params['D_m2_s']
    r_apt = config.get('aptamer_radius_m', 1e-9)  # 1 nm default
    tau_diff = r_apt**2 / D
    
    return tau_bind / tau_diff


def validate_system_parameters(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate system parameters and return validation report.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary
        
    Returns
    -------
    dict
        Validation report with warnings and errors
    """
    warnings = []
    errors = []
    
    if 'temperature_K' in config:
        T = config['temperature_K']
        if not (293 <= T <= 320):
            warnings.append(
                f"Temperature {T} K is outside the "
                "typical physiological range (293-320 K)."
            )
    
    for nt_type in config.get('neurotransmitters', {}):
        try:
            params = get_nt_params(config, nt_type)
            
            if params.get('D_m2_s', 0) <= 0:
                errors.append(f"Invalid diffusion coefficient for {nt_type}")
                
            if nt_type.upper() not in {'CTRL', 'CONTROL'} and params.get('k_on_M_s', 0) <= 0:
                errors.append(f"Invalid k_on for {nt_type}")
                
            if params.get('k_off_s', 0) < 0:
                errors.append(f"Invalid k_off for {nt_type}")
                
        except Exception as e:
            errors.append(f"Error processing {nt_type}: {e}")
    
    return {
        'warnings': warnings,
        'errors': errors,
        'valid': len(errors) == 0
    }


def molecules_to_molar(n_molecules: float, volume_m3: float) -> float:
    """
    Convert number of molecules to molar concentration.
    
    Parameters
    ----------
    n_molecules : float
        Number of molecules
    volume_m3 : float
        Volume in m³
        
    Returns
    -------
    float
        Concentration in M (mol/L)
    """
    moles = n_molecules / AVOGADRO
    volume_L = volume_m3 * 1000  # m³ to L
    return moles / volume_L


def calculate_effective_volume(distance_m: float, alpha: float) -> float:
    """
    Calculate effective volume for molecular communication.
    
    Parameters
    ----------
    distance_m : float
        Distance in meters
    alpha : float
        Geometry factor
        
    Returns
    -------
    float
        Effective volume in m³
    """
    return (4/3) * np.pi * (alpha * distance_m)**3
