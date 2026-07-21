"""Normalize scalar types at the YAML-to-simulator configuration boundary."""

from typing import Dict, Any, Union


def convert_numeric_strings(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively convert string representations of numbers to floats.
    
    Handles scientific notation (e.g., '1e6', '4e8') and underscores.
    
    Parameters
    ----------
    config : dict
        Configuration dictionary from YAML
        
    Returns
    -------
    dict
        Configuration with numeric strings converted to float/int
    """
    def convert_value(value: Any) -> Any:
        if isinstance(value, str):
            try:
                cleaned = value.replace('_', '')
                return float(cleaned)
            except ValueError:
                return value
        elif isinstance(value, dict):
            return {k: convert_value(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [convert_value(item) for item in value]
        else:
            return value
    
    return convert_value(config)


def preprocess_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize configuration values to the simulator's numeric types.
    
    Parameters
    ----------
    config : dict
        Raw configuration from YAML
        
    Returns
    -------
    dict
        Processed configuration
    """
    config = convert_numeric_strings(config)

    # Site counts are discrete even though the generic conversion above emits floats.
    if 'N_apt' in config:
        config['N_apt'] = int(config['N_apt'])

    if 'N_c' in config:
        config['N_c'] = float(config['N_c'])
        
    return config
