"""Post-amp effect chains for the inner (ST-ITO) loop.

Two interchangeable chains, both in the plugin-dict format st-ito's
``process_audio`` / ``run_es`` expect:

- ``basic``: pure Python (st-ito's 6-band parametric EQ + pedalboard
  Delay/Reverb). Runs anywhere, no downloads. Good for prototyping and the
  synthetic benchmark. Live playback needs equivalent DAW plugins, so presets
  are approximate.
- ``vst``: the cross-platform free VST3s from the ST-ITO paper
  (ZamEQ2, FlyingDelay, TAL-Reverb-4). The same plugins exist on Linux (WSL,
  for optimization) and Windows (DAW, for playing), so presets transfer
  exactly. ZamEQ2 is only a 2-band EQ.
"""

from __future__ import annotations

import os
from typing import Dict

# ST-ITO's fixed host parameters for ZamEQ2 (see st-ito scripts/run_optim.py)
_ZAMEQ2_FIXED = {
    "buffer_size_frames": 0.03125,
    "sample_rate_frames": 0.11484374850988388,
    "current_program": 0.0,
    "peaks_on": 0,
}

VST_FILES = {
    "ZamEQ2": "ZamEQ2.vst3",
    "FlyingDelay": "FlyingDelay.vst3",
    "TAL-Reverb-4": "TAL-Reverb-4.vst3",
}


def basic_chain() -> Dict[str, dict]:
    from st_ito.effects import BasicDelay, BasicParametricEQ, BasicReverb

    return {
        "ParametricEQ": {"class_path": BasicParametricEQ, "num_channels": 1, "fixed_parameters": {}},
        "Delay": {"class_path": BasicDelay, "num_channels": 2, "fixed_parameters": {}},
        "Reverb": {"class_path": BasicReverb, "num_channels": 2, "fixed_parameters": {}},
    }


def vst_chain(plugin_dir: str) -> Dict[str, dict]:
    fixed = {
        "ZamEQ2": _ZAMEQ2_FIXED,
        "FlyingDelay": {"bypass": 0.0},
        "TAL-Reverb-4": {"bypass": 0.0, "on_off": 1.0},
    }
    channels = {"ZamEQ2": 1, "FlyingDelay": 2, "TAL-Reverb-4": 2}
    return {
        name: {
            "vst_filepath": os.path.join(plugin_dir, fname),
            "num_channels": channels[name],
            "fixed_parameters": fixed[name],
        }
        for name, fname in VST_FILES.items()
    }


def instantiate(plugins: Dict[str, dict]):
    """Load every plugin once and fill in instance / parameter names.

    Returns the initial parameter vector (raw values in [0, 1]) as a list,
    mirroring st-ito's run_optim.py.
    """
    import pedalboard

    init = []
    for plugin in plugins.values():
        if "vst_filepath" in plugin:
            inst = pedalboard.load_plugin(plugin["vst_filepath"])
        else:
            inst = plugin["class_path"]()
        names = list(inst.parameters.keys())
        plugin["instance"] = inst
        plugin["parameter_names"] = names
        plugin["num_params"] = len(names)
        init += [inst.parameters[n].raw_value for n in names]
    return init
